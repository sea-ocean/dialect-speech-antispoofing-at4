import unittest
import numpy as np
import torch

from src.metrics import compute_eer, compute_min_tdcf, evaluate_scores
from src.models import AASIST, LCNN, XLSRHACA, XLSRLinear, XLSRSLS, compute_oc_prototype_loss


class TestDeepLearningModelsAndMetrics(unittest.TestCase):
    def test_all_models_forward_and_loss(self):
        wav = torch.randn(4, 16000)
        mel = torch.randn(4, 64, 99)
        mu = torch.randn(4, 24, 1024)
        sd = torch.abs(torch.randn(4, 24, 1024))
        labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)

        logits_l, emb_l = LCNN()(mel)
        self.assertEqual(logits_l.shape, (4, 2))
        self.assertEqual(emb_l.shape, (4, 128))

        logits_a, emb_a = AASIST()(wav)
        self.assertEqual(logits_a.shape, (4, 2))
        self.assertEqual(emb_a.shape, (4, 128))

        for m in (XLSRLinear(), XLSRSLS(), XLSRHACA()):
            logits, emb = m(mu, sd)
            self.assertEqual(logits.shape, (4, 2))
            self.assertEqual(emb.shape, (4, 128))

        haca = XLSRHACA()
        logits, emb = haca(mu, sd)
        loss = compute_oc_prototype_loss(emb, labels)
        loss.backward()
        self.assertIsNotNone(haca.layer_bias.grad)

    def test_metrics_exact(self):
        bon = np.array([0.85, 0.91, 0.78, 0.94])
        spf = np.array([0.12, 0.23, 0.08, 0.31])
        eer, _ = compute_eer(bon, spf)
        tdcf = compute_min_tdcf(bon, spf)
        self.assertAlmostEqual(eer, 0.0, places=5)
        self.assertAlmostEqual(tdcf, 0.0, places=5)

        res = evaluate_scores(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1]))
        self.assertEqual(res["eer_pct"], 0.0)
        self.assertEqual(res["f1_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
