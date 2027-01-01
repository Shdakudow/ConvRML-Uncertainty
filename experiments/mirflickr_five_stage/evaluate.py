"""Evaluate the validation-selected Five-stage model using the paper's MIRFLICKR protocol."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from dataloader import ImagePairs
from evaluation.diagnostics import summarize
from group_scale import bounds, center_radius, profile, certify
from models import model_from_checkpoint
from torchmetrics.functional.image import structural_similarity_index_measure
from quantile import QUTCCCalibration

HERE = Path(__file__).resolve().parent


def batches(dataset):
    return DataLoader(dataset, batch_size=2, shuffle=False, num_workers=2)


def im2im_fit(model, data, device, indices):
    """Keep Tiny's split of 10 optimization and 2,990 calibration images."""
    opt = indices['optimization_indices']
    cal = indices['calibration_indices']
    assert len(opt) == 10 and sorted(opt + cal) == list(range(len(data)))
    images = batches(Subset(data, opt + cal))
    cache = None
    for i, (x, y) in enumerate(images):
        _, a, b = model.bounds(x.to(device))
        if cache is None:
            cache = [torch.empty((len(data), *y.shape[1:]), device=device) for _ in range(3)]
        for buf, value in zip(cache, (y, *center_radius(a,b))):
            start = i * images.batch_size
            buf[start:start+len(x)].copy_(value)
    # Match the Tiny fit's CPU order statistics, then evaluate coverage on GPU.
    groups, relative = profile(*(buf[:10].cpu() for buf in cache), 5, .1)
    assert len(relative) == 5
    factor, risk = certify([buf[10:] for buf in cache], relative[groups].to(device), .1)
    scales = relative * factor
    return dict(procedure="Empirical multiplicative K=5", scales=scales.tolist(),
                relative_scales=relative.tolist(), factor=factor, groups=groups,
                scale_map=scales[groups], n_optimization_images=10, n_images=len(cal),
                calibration_coverage=1-risk, target_coverage=.9, **indices)


def test_metrics(predict, loader, method, device, perceptual, out):
    psnr = PeakSignalNoiseRatio(data_range=1., dim=(1,2,3)).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.).to(device)
    metrics = {}
    scenes = []

    def predictions():
        covered = total = crossed = n = 0
        width = distance = 0.
        for x,y in loader:
            y = y.to(device)
            center, lo, hi = predict(x.to(device))
            psnr.update(center,y)
            ssim.update(center,y)
            lpips = perceptual(center.clip(0,1),y).reshape(-1)
            distance += float(lpips.sum())
            image_scores = torch.stack([
                structural_similarity_index_measure(center,y,data_range=1.,reduction="none").reshape(-1),
                -10*(center-y).square().mean((1,2,3)).log10(),
                lpips,
                ((lo<=y)&(y<=hi)).float().mean((1,2,3)),
                (hi-lo).relu().mean((1,2,3))
            ],dim=1)
            for j,(a,b,c,d,e) in enumerate(image_scores.tolist()):
                scenes.append(dict(id=loader.dataset.rows[n+j]["id"],ssim=a,psnr=b,
                                   lpips=c,coverage=d,mean_interval_width=e))
            perceptual.reset()
            covered += int(((lo<=y)&(y<=hi)).sum())
            crossed += int((lo>hi).sum())
            total += y.numel()
            n += len(y)
            width += float((hi-lo).relu().sum(dtype=torch.float64))
            if n % 250 == 0:
                print('Test images', n, flush=True)
            yield from zip(*(a.cpu().numpy() for a in (center,y,lo,hi)))
        assert n == len(loader.dataset)
        metrics.update(ssim=float(ssim.compute()), psnr=float(psnr.compute()),
                       lpips=distance/n, coverage=covered/total,
                       crossing=crossed/total, mean_interval_width=width/total)

    diag = summarize(predictions(), absolute_width=method=='qutcc', scenes=scenes)
    assert len(scenes) == len(loader.dataset)
    (out/"per_image.json").write_text(json.dumps(scenes,allow_nan=False)+"\n")
    rates = diag['quartiles']
    pooled = 1 - sum(q['misses'] for q in rates)/sum(q['count'] for q in rates)
    assert abs(metrics['coverage'] - pooled) < 1e-10
    metrics.update({k:diag[k] for k in ('patch_pearson','patch_spearman')})
    metrics.update({f'q{i+1}_miss':q['miss_rate'] for i,q in enumerate(rates)})
    return metrics, diag


@torch.inference_mode()
def run(method, manifest, out):
    torch.manual_seed(777)
    device = torch.device('cuda')
    tiny = json.loads((HERE/'tiny.json').read_text())[method]
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == tiny['manifest_sha256']
    checkpoint = out/'best_through_epoch_050.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['method']==method and saved['model_size']=='five_stage'
    assert saved['selected_through_epoch']==50 and saved['dataset_size']==17999
    model = model_from_checkpoint(saved)
    model.to(device).eval()
    info = dict(method=method,model_size="five_stage", selected_epoch=saved['epoch'], validation_ssim=saved['validation_ssim'],
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                manifest_sha256=tiny['manifest_sha256'], seed=777, test_used_for_fitting=False)
    print('Selected',info,flush=True)
    data = ImagePairs(manifest, 'calibration')
    assert len(data)==3000
    if method=='qutcc':
        fitter = QUTCCCalibration(model)
        params = fitter.fit(batches(data),device)
        predict = fitter.predict
    else:
        ids = json.loads((HERE/'calibration_order.json').read_text())
        params = im2im_fit(model, data, device, ids)
        scale = params['scale_map'].to(device)
        def predict(x):
            center, a,b = model.bounds(x)
            return center, *bounds(*center_radius(a,b),scale)
    torch.save(dict(parameters=params,provenance=info),out/'parameters.pt')
    info['calibration'] = {k:v for k,v in params.items() if not torch.is_tensor(v) and not k.endswith('_indices')}
    print(info['calibration'],flush=True)
    test = ImagePairs(manifest,'test')
    assert len(test)==2000
    perceptual = LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True,reduction='none')
    scores,diag = test_metrics(predict,batches(test),method,device,perceptual.to(device).eval(),out)
    delta = {k:v-tiny['metrics'][k] if v is not None else None for k,v in scores.items()}
    small = json.loads((out.parents[1]/'mirflickr_small_20261224'/method/'comparison.json').read_text())
    assert small['manifest_sha256']==tiny['manifest_sha256']
    delta_small = {k:v-small['test'][k] for k,v in scores.items() if v is not None}
    base = json.loads((out.parents[1]/'mirflickr_base_20261228'/method/'comparison.json').read_text())
    assert base['manifest_sha256']==tiny['manifest_sha256']
    delta_base = {k:v-base['test'][k] for k,v in scores.items() if v is not None}
    info.update(n_test=len(test),test=scores,diagnostics=diag,tiny=tiny,
                five_stage_minus_tiny=delta,five_stage_minus_small=delta_small,five_stage_minus_base=delta_base)
    tmp = out/'comparison.tmp'
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    tmp.replace(out/'comparison.json')
    print('Five-stage',scores,'Five-stage minus Base',delta_base,flush=True)


if __name__=='__main__':
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))

