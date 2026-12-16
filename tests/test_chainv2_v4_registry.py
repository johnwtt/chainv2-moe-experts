import tempfile
import unittest
from pathlib import Path

import numpy as np

from chainv2_moe.registry import SpecialistRegistry, aggregate_c2_session_scores


class ModularV4RegistryTests(unittest.TestCase):
    def test_zero_forget_incremental_specialist_addition_and_persistence(self):
        rng = np.random.default_rng(7)
        dim = 32
        ben = rng.normal(0.0, 0.5, size=(600, dim)).astype(np.float32)
        cal_ben = rng.normal(0.0, 0.5, size=(1000, dim)).astype(np.float32)
        c2 = rng.normal(2.5, 0.4, size=(120, dim)).astype(np.float32)
        ransom = rng.normal(-2.5, 0.4, size=(120, dim)).astype(np.float32)

        reg = SpecialistRegistry(hidden_size=dim, width=32, device="cpu")
        info_c2 = reg.fit_specialist("c2_tasking_beacon", c2, ben, cal_ben, cal_q=0.995, epochs=12, seed=7)
        self.assertLessEqual(info_c2["cal_far"], 0.01)

        scores_c2_before = reg.score_all(c2)["c2_tasking_beacon"].copy()
        w_before = {k: v.detach().clone() for k, v in reg.heads["c2_tasking_beacon"].state_dict().items()}

        # Adding a brand-new specialist later must NOT touch existing weights or scores
        info_rw = reg.fit_specialist("ransomware", ransom, np.vstack([ben, c2]), cal_ben, cal_q=0.995, epochs=12, seed=8)
        self.assertLessEqual(info_rw["cal_far"], 0.01)
        scores_c2_after = reg.score_all(c2)["c2_tasking_beacon"]
        np.testing.assert_allclose(scores_c2_before, scores_c2_after, atol=0.0)
        for k, v in reg.heads["c2_tasking_beacon"].state_dict().items():
            self.assertTrue((v == w_before[k]).all())

        # Save each specialist independently and reload cleanly
        with tempfile.TemporaryDirectory() as td:
            saved = reg.save_all(td)
            self.assertEqual(set(saved), {"c2_tasking_beacon", "ransomware"})
            reloaded = SpecialistRegistry.load_dir(td, device="cpu")
            self.assertEqual(set(reloaded.names()), {"c2_tasking_beacon", "ransomware"})
            flag, pred_fam, _, _ = reloaded.predict(np.vstack([cal_ben, c2, ransom]))
            self.assertLessEqual(float(flag[:len(cal_ben)].mean()), 0.02)
            self.assertGreaterEqual(float((pred_fam[len(cal_ben):len(cal_ben) + len(c2)] == "c2_tasking_beacon").mean()), 0.90)
            self.assertGreaterEqual(float((pred_fam[len(cal_ben) + len(c2):] == "ransomware").mean()), 0.90)

    def test_causal_c2_session_aggregation_rescues_followon_without_future_leakage(self):
        # 5 flows: 1 early unflagged flow (t=0), 2 high-confidence hits (t=10, t=20),
        # 1 follow-on edr_seen=0 beacon (t=30) on same C2 pair, and 1 unrelated benign flow (t=35)
        src = ["10.20.0.23", "10.20.0.23", "10.20.0.23", "10.20.0.23", "10.20.0.24"]
        dst = ["203.0.113.80", "203.0.113.80", "203.0.113.80", "203.0.113.80", "203.0.113.80"]
        ts = [0.0, 10.0, 20.0, 30.0, 35.0]
        raw = np.array([-3.0, 2.0, 2.5, -2.0, -3.0], dtype=np.float64)
        thr = 1.0

        agg = aggregate_c2_session_scores(src, dst, ts, raw, thr, window_s=600.0, min_hits=2, boost=2.5)
        # Flow 0 (t=0) must NOT be boosted (causal: no future leakage)
        self.assertEqual(agg[0], -3.0)
        # Flow 3 (t=30) after 2 prior hits on same (src, dst) IS rescued >= thr
        self.assertGreaterEqual(agg[3], thr)
        # Unrelated host (10.20.0.24) is untouched
        self.assertEqual(agg[4], -3.0)

        # High seed_threshold prevents marginal hits from seeding benign sessions
        agg_strict = aggregate_c2_session_scores(
            src, dst, ts, raw, thr, dst_ports=[8443, 8443, 8443, 8443, 443], seed_threshold=3.0, window_s=600.0, min_hits=2
        )
        self.assertEqual(agg_strict[3], -2.0)


if __name__ == "__main__":
    unittest.main()
