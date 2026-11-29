# DiffuserCam · MC dropout

[Download best weights (.pt)](https://github.com/Shdakudow/ConvRML-Uncertainty/releases/download/uq-weights-20261120/diffusercam-mcdropout-epoch-049.pt) · Epoch 49 · Validation SSIM 0.91952

[Calibration parameters](calibration.pt) · [Test results and checkpoint SHA-256](results.json)

Shared λ = 2.2261131 (2,000 grid points). Coverage was 90.065% on calibration and 89.883% across 5,000 test images. Mean test interval width was 0.02708.

Run from the repository root with the downloaded checkpoint in the current directory.

```python
import torch
from models import make_model

checkpoint = torch.load("diffusercam-mcdropout-epoch-049.pt", map_location="cpu", weights_only=True)
model = make_model(checkpoint["method"], checkpoint["height"], checkpoint["width"], checkpoint["dataset_size"])
model.load_state_dict(checkpoint["model"])
model.eval()
```
