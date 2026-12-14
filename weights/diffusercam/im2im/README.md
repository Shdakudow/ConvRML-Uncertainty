# DiffuserCam · Im2im

[Download best weights (.pt)](https://github.com/Shdakudow/ConvRML-Uncertainty/releases/download/uq-weights-20261120/diffusercam-im2im-epoch-049.pt) · Epoch 49 · Validation SSIM 0.92332

[Calibration parameters](calibration.pt) · [Test results and checkpoint SHA-256](results.json)

K-RCPS scales native interval widths by **0.9776010513** about their midpoints. The spatial offset is zero at every pixel. Coverage was **91.217%** on calibration and **91.151%** across 5,000 test images. Mean test interval width was **0.03290**.

Run from the repository root with the downloaded checkpoint in the current directory.

```python
import torch
from calibration.calibration import KRCPS
from models import make_model

checkpoint = torch.load("diffusercam-im2im-epoch-049.pt", map_location="cpu", weights_only=True)
model = make_model(checkpoint["method"], checkpoint["height"], checkpoint["width"], checkpoint["dataset_size"])
model.load_state_dict(checkpoint["model"])
model.eval()
calibrator = KRCPS(model)
calibrator.parameters = torch.load("weights/diffusercam/im2im/calibration.pt", map_location="cpu", weights_only=True)["parameters"]
# center, lower, upper = calibrator.predict(measurement)
```
