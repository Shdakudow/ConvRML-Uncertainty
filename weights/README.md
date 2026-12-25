# ConvNeXt-Tiny weights

All downloads below use ConvNeXt-Tiny. [Training instructions](../README.md#training-and-checkpoint-selection) cover both Tiny and Small. Each new Small checkpoint needs its own fitted calibration parameters.

Choose a model to download its selected checkpoint as a PyTorch file. Each model folder includes its calibration parameters and test results. Coverage counts RGB pixel-channel values.

| Dataset | Model | Selected epoch | Fitted parameter | Calibration coverage | Test coverage | Mean test width (raw) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| MIRFLICKR | [QUTCC](mirflickr/qutcc/) | 49 | q lower = 0.041503906, q upper = 0.97680664 | 90.062% | 89.973% | 0.13018 |
| MIRFLICKR | [Im2im](mirflickr/im2im/) | 50 | Spatial offset (min 0, mean 0.00895018, max 0.0179004) | 91.070% | 90.895% | 0.11386 |
| MIRFLICKR | [MSE ensemble (demo)](mirflickr/ensemble_mse/) | 47 | Shared λ = 2.80140066 (2,000 grid points) | 90.033% | 90.088% | 0.09352 |
| MIRFLICKR | [Gaussian NLL ensemble](mirflickr/ensemble/) | 49 | Shared λ = 0.90045023 (2,000 grid points) | 90.519% | 90.309% | 0.13664 |
| MIRFLICKR | [MC dropout](mirflickr/mcdropout/) | 44 | Shared λ = 3.0015008 (2,000 grid points) | 90.056% | 90.076% | 0.10788 |
| DiffuserCam | [QUTCC](diffusercam/qutcc/) | 48 | q lower = 0.098632812, q upper = 0.90820312 | 90.053% | 90.080% | 0.02764 |
| DiffuserCam | [Im2im](diffusercam/im2im/) | 49 | Width scale 0.9776010513, spatial offset 0 | 91.217% | 91.151% | 0.03290 |
| DiffuserCam | [Deep ensemble](diffusercam/ensemble/) | 50 | Shared λ = 0.62531263 (2,000 grid points) | 90.273% | 90.289% | 0.03677 |
| DiffuserCam | [MC dropout](diffusercam/mcdropout/) | 49 | Shared λ = 2.2261131 (2,000 grid points) | 90.065% | 89.883% | 0.02708 |

[Training archive](archive.md)
