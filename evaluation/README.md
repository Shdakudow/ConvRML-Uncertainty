# Evaluating reconstruction uncertainty

Use the calibrated lower and upper bounds and the central reconstruction for the same held-out image. The functions take NumPy arrays. Convert a PyTorch prediction with `tensor.detach().cpu().numpy()` before calling them. Supply one floating-point RGB image at a time in channel-first order `(3, H, W)`, with prediction and target in the same intensity units.

```python
from evaluation.maps import error_and_width, gaussian_blur, interval_metrics
from evaluation.image_error_correlations import correlations
from evaluation.sparsification_error import ause

error, width = error_and_width(prediction, target, lower, upper,
                               absolute_width=(method == "qutcc"))
scores = interval_metrics(target, lower, upper)
scores.update(correlations(error, width))
scores["ause"] = ause(error, width)

# Optional spatial comparison, with Gaussian sigma = 2 pixels by default.
smoothed = correlations(gaussian_blur(error), gaussian_blur(width))
```

- **AUSE** removes pixels in descending uncertainty order and compares the retained mean absolute error with the best possible ordering by true error. Both curves use the full-image MAE as their scale. Integration uses removal fractions 0%, 1%, …, 99%. Lower is better. Perfect reconstructions receive zero.
- **Spearman and Pearson** compare the two spatial maps within each image. The published Spearman and AUSE scores use unsmoothed maps. Average image scores over the test split, excluding undefined correlations and reporting their valid image count.
- **Width maps** for QUTCC use the absolute channel-wise endpoint difference before averaging over RGB, matching the published ranking evaluation. **Raw mean interval width** counts a crossed channel as zero length. Coverage uses inclusive endpoints; crossing counts upper below lower. Pool these three metrics by RGB value count when images differ in size.
- Reconstruction SSIM, PSNR and LPIPS already use TorchMetrics in the [test evaluator](../calibration/calibration_run.py).

### MIRFLICKR uncertainty failures

[Width-stratified risk](width_stratified_risk.py) measures misses by interval-width quartile.
[Patch error correlations](patch_error_correlations.py) measures local Pearson and Spearman
correlations between reconstruction error and interval width. The MIRFLICKR runner feeds
the same predictions to both methods.

Run each method on the full paired test split with its released checkpoint and original
split manifest. The runner checks both SHA-256 hashes against the weights metadata.
Python 3.11+, NumPy, SciPy ≥1.14 and the repository inference dependencies are required.

```sh
python -m evaluation.mirflickr_diagnostics ensemble_mse checkpoint.pt mirflickr_split.json ensemble_mse.json
```

The same command accepts `qutcc`, `im2im`, and `mcdropout`. It uses the published
calibration parameters, 50 dropout passes, or the population variance of the ten MSE
ensemble member predictions, as appropriate. Quartile metrics use raw intervals. For patch correlations both complete maps are Gaussian-blurred at σ = 2 pixels as specified in the MRI paper.

For a newly trained Tiny, Small or Base checkpoint, supply its own fitted parameters. The runner reads the backbone size from the checkpoint and verifies that the parameters match both the checkpoint and the manifest.

```sh
python -m evaluation.mirflickr_diagnostics qutcc runs/small/qutcc/best_through_epoch_050.pt \
  mirflickr_split.json runs/small/qutcc/diagnostics.json \
  --parameters runs/small/qutcc/calibration/parameters.pt
```

- **Original Im2im code** (`im2im_reference`). The released evaluator samples one signed interval width per image, adds uniform jitter below 1e-6, and groups **image-wide** miss rates by the sampled widths. Our MIT-attributed adaptation uses its PyTorch quantile and bucketize operations, with independent seeded sampling and jitter for reproducibility. Sampled widths at or below zero after jitter fall outside the upstream bins and their count is reported. [Pinned upstream implementation](https://github.com/aangelopoulos/im2im-uq/blob/92124f5f5ac6954eb66f03e20735d8f12f47b797/core/calibration/calibrate_model.py#L31-L60)
- **All-channel extension** (`quartiles`). Pool raw RGB-channel intervals over the test split
  separately for each method. Compute the three test-width quartiles and count misses
  in each bin, from narrowest to widest. Endpoint equality is covered. Crossed bounds
  have zero interval length and count as misses. Ties at a cutoff stay in the lower
  bin, so counts can differ. JSON includes cutoffs, denominators and miss counts.
  These cutoffs describe the test predictions and do not recalibrate the models.
  [Angelopoulos et al., section 4](https://proceedings.mlr.press/v162/angelopoulos22a/angelopoulos22a.pdf#page=5)
- **Patch correlation.** Split each RGB-averaged error and width map into a 10 × 10
  grid. For 270 × 480 MIRFLICKR images each patch is 27 × 48 pixels. Compute Pearson
  with SciPy and Spearman via SciPy average ranks followed by Pearson across pixels within each patch, average over valid patches
  within each image, then average images equally. Constant patches have undefined
  correlation and are excluded. Valid patch and image counts accompany the scores.
  QUTCC uses its absolute endpoint difference for spatial ranking as above.
  [MRI reconstruction study, Table II](https://pmc.ncbi.nlm.nih.gov/articles/PMC12869417/)

Set `TMPDIR` to scratch storage if needed. Exact pooled quartiles use temporary
float32 files for all widths and missed widths (about 3.4 GB per full MIRFLICKR run
at 10% misses). Files are removed when summarization exits.
