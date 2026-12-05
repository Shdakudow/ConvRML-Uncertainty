# Evaluating reconstruction uncertainty

Use the calibrated lower and upper bounds and the central reconstruction for the same held-out image. The functions take NumPy arrays. Convert a PyTorch prediction with `tensor.detach().cpu().numpy()` before calling them. Supply one floating-point RGB image at a time in channel-first order `(3, H, W)`, with prediction and target in the same intensity units.

```python
from evaluation.maps import error_and_width, gaussian_blur, interval_metrics
from evaluation.ranking import ause, correlations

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
