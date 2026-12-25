"""CPU checks for the two encoder sizes and the MIRFLICKR comparison."""
import unittest
from unittest.mock import patch

import torch

from calibration.empirical_k5 import bounds, fit_factor, group_scales
from models import make_model, model_from_checkpoint
from models.mcdropout import MCDropout


class BackboneTests(unittest.TestCase):
    def test_all_heads(self):
        for size, depth in [("tiny", 9), ("small", 27)]:
            for method in ("qutcc", "im2im", "ensemble_mse", "ensemble_nll", "mcdropout"):
                with self.subTest(size=size, method=method):
                    model = make_model(method, 32, 32, 100, model_size=size, ensemble_members=1)
                    member = model.members[0] if hasattr(model, "members") else model
                    stages = member.backbone.encoder.stages
                    self.assertEqual([len(stage) for stage in stages], [3, 3, depth, 3])
                    if method == "qutcc":
                        self.assertEqual(len(model.encoder_film[2]), depth)
                    del member, model, stages

    def test_checkpoint_round_trip(self):
        image = torch.rand(1, 3, 31, 30)
        for size in ("tiny", "small"):
            model = make_model("im2im", 31, 30, 100, model_size=size).eval()
            saved = dict(method="im2im", height=31, width=30, dataset_size=100,
                         model=model.state_dict())
            if size == "small":
                saved["model_size"] = size
            restored = model_from_checkpoint(saved).eval()
            with torch.inference_mode():
                self.assertEqual(restored.center(image).shape, image.shape)
                torch.testing.assert_close(restored(image), model(image))
            del restored, saved, model

    def test_dropout_spread(self):
        model = MCDropout(torch.nn.Identity(), 17999)
        samples = torch.linspace(.3, .7, 50).reshape(50, 1, 1, 1, 1)
        with patch.object(model, "predict_samples", return_value=samples):
            mean, lower, upper = model.bounds(None)
        torch.testing.assert_close(mean, samples.mean(0))
        torch.testing.assert_close(upper - lower, 2 * 1.6448536 * samples.std(0, unbiased=False))

    def test_empirical_group_fit(self):
        center = torch.full((10, 3, 2, 5), .5)
        target = center + torch.arange(1, 11).reshape(2, 5) * .01
        radius = torch.full_like(target, .05)
        groups, scales = group_scales(target, center, radius)
        self.assertEqual(len(scales), 5)
        factor, coverage = fit_factor([target, center, radius], scales[groups])
        lower, upper = bounds(center, radius, factor * scales[groups])
        self.assertGreaterEqual(coverage, .9)
        self.assertAlmostEqual(coverage, ((target >= lower) & (target <= upper)).float().mean().item())


if __name__ == "__main__":
    unittest.main()
