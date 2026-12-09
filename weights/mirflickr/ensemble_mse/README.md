# MIRFLICKR MSE ensemble

[Download the ten-member checkpoint (.pt, 1.44 GB)](https://github.com/Shdakudow/ConvRML-Uncertainty/releases/download/mirflickr-mse-ensemble-20261209/mirflickr-ensemble-mse-10members-epoch-047.pt) · [Calibration parameters](calibration.pt) · [Full results](results.json) · [Live demo](https://shdakudow.github.io/ConvNeXt-Diffusercam-UQ-Demo/)

Each ConvNeXt member trained for 50 epochs with MSE on its RGB prediction. The ensemble at **epoch 47** had the highest validation SSIM (**0.83043**). The download contains all ten members.

### Calibration

For each RGB channel at each pixel, the reconstruction is the mean of the ten predictions. The spread is their population standard deviation (divisor 10). The deployed interval is **mean ± 2.80140066 × 1.64485 × spread**, with the numerical floor implemented in `scaled_bounds`. The calculation uses only the members’ RGB predictions.

On 3,000 separate calibration images, a 2,000-point uniform grid from 0 to 50 selected the first scale whose empirical RGB-channel miss rate fell below 0.0997. Coverage reached **90.033%** at the selected scale and **89.858%** at the preceding grid point. The same scale applies to paired test images, named captures and videos.

### Held-out test results

| Images | SSIM ↑ | PSNR ↑ | LPIPS ↓ | RGB-channel coverage | Mean width, raw | Mean width within [0,1] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 0.83161 | 26.820 dB | 0.24222 | 90.088% | 0.09352 | 0.08985 |

PSNR and SSIM use the raw reconstruction. LPIPS uses the reconstruction clipped to [0,1]. Coverage counts RGB target values inside the raw interval. The final column measures the length of the interval after intersection with [0,1].

### Reproduce the interval

Run from the repository root with the downloaded checkpoint in the current directory. Pass a normalized RGB measurement with shape `[batch, 3, 270, 480]` to `predict`.

```python
import torch
from calibration.global_grid import scaled_bounds
from models import make_model
from models.common import gaussian_interval_from_mean_variance

ck = torch.load("mirflickr-ensemble-mse-10members-epoch-047.pt", map_location="cpu", mmap=True, weights_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = make_model("ensemble", ck["height"], ck["width"], ck["dataset_size"])
model.load_state_dict(ck["model"])
model.to(device).eval()
fit = torch.load("weights/mirflickr/ensemble_mse/calibration.pt", weights_only=True)

@torch.inference_mode()
def predict(measurement):
    image = measurement.to(device)
    predictions = torch.stack([member(image)[0] for member in model.members])
    center = predictions.mean(dim=0)
    variance = predictions.var(dim=0, unbiased=False)
    lower, upper = gaussian_interval_from_mean_variance(center, variance)
    lower, upper = scaled_bounds(center, lower, upper, fit["parameters"]["scale"])
    return center, lower, upper
```

Checkpoint SHA-256: `ec5893b022350553705b836fd4deb6b967d46d840f266d0f840fd86f85fa419e`
