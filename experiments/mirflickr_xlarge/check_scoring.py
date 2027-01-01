"""Small deterministic CPU checks of both fit and scoring paths."""
import json
import tempfile
from pathlib import Path
import torch
from torch.utils.data import TensorDataset, DataLoader
from evaluate import QUTCCCalibration, im2im_fit, test_metrics, bounds, center_radius

class SimulatedModel(torch.nn.Module):
    def forward(self, x, q):
        return x + (q-.5)*(.1+x*.1)

    def bounds(self, x, l=.05, u=.95):
        return x,self(x,l),self(x,u)

class MockDistance:
    def __call__(self, center, y):
        return (center-y).abs().mean((1,2,3))

    def reset(self):
        pass


if __name__=='__main__':
    torch.manual_seed(777)
    torch.set_num_threads(2)
    x=torch.rand(30,3,32,32)*.8+.1
    y=(x + torch.randn_like(x)*.045).clip(0,1)
    model=SimulatedModel()
    dataset=TensorDataset(x,y)
    dataset.rows=[dict(id=i) for i in range(len(dataset))]
    loader=DataLoader(dataset,batch_size=10)
    q=QUTCCCalibration(model)
    q.fit(loader,'cpu')
    idx=dict(optimization_indices=list(range(10)),calibration_indices=list(range(10,30)))
    params=im2im_fit(model,dataset,'cpu',idx)
    assert .9 <= params['calibration_coverage'] < .901
    def im(z):
        c,l,u=model.bounds(z)
        return c,*bounds(*center_radius(l,u),params['scale_map'])
    for method,predict in [('qutcc',q.predict),('im2im',im)]:
        with tempfile.TemporaryDirectory() as folder:
            scores,diagnostics=test_metrics(predict,loader,method,'cpu',MockDistance(),Path(folder))
            assert len(json.loads((Path(folder)/'per_image.json').read_text())) == len(dataset)
        assert diagnostics['images']==30 and 0 < scores['coverage'] < 1
        json.dumps([scores,diagnostics],allow_nan=False)
        print(method, 'calibration and scoring smoke test passed')

