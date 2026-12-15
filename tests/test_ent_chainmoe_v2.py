import unittest
import numpy as np
import pandas as pd

import ent_ch_chainmoe_eval as EV
from chainv2_moe.model import CLASSES, SPECIALISTS


class ChainMoEV2Tests(unittest.TestCase):
    def test_calibrate_union_thresholds_respects_budget(self):
        rng = np.random.default_rng(42)
        n = 2000
        probs = np.zeros((n, len(CLASSES)), dtype=np.float64)
        probs[:, 0] = rng.uniform(0.6, 0.999, size=n)
        probs[:, 1:] = (1.0 - probs[:, :1]) / (len(CLASSES) - 1)
        specs = {f: rng.normal(-3.0, 1.0, size=n) for f in SPECIALISTS}
        g_thr, s_thrs, cal_far = EV.calibrate_union_thresholds(probs, specs, global_q=0.995, spec_q=0.9985)
        self.assertLessEqual(cal_far, 0.015)
        self.assertEqual(set(s_thrs.keys()), set(SPECIALISTS))

    def test_specialist_rescues_missed_c2_and_assigns_family(self):
        df = pd.DataFrame({"family": ["benign", "c2_tasking_beacon"]})
        probs = np.array([
            [0.95, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005, 0.005],
            [0.70, 0.05, 0.15, 0.02, 0.02, 0.02, 0.02, 0.02],
        ])
        specs = {
            "c2_tasking_beacon": np.array([-4.0, 2.5]),
            "exfiltration": np.array([-4.0, -3.0]),
            "lateral_movement": np.array([-4.0, -3.0]),
        }
        rep = EV.score_dataset(
            "unit", df, probs, specs,
            g_thr=0.50,
            s_thrs={"c2_tasking_beacon": 1.0, "exfiltration": 1.0, "lateral_movement": 1.0},
        )
        self.assertEqual(rep["far"], 0.0)
        self.assertEqual(rep["recall"]["c2_tasking_beacon"]["recall"], 1.0)
        self.assertEqual(rep["recall"]["c2_tasking_beacon"]["class_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
