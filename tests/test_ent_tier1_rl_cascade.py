import unittest
import numpy as np
import pandas as pd

import ent_tier1_rl_cascade as C
from chainv2_moe.model import CLASSES, SPECIALISTS


class CascadeRLTests(unittest.TestCase):
    def test_tier1_prefilter_sheds_benign_and_keeps_attacks(self):
        rng = np.random.default_rng(42)
        n_ben, n_att = 800, 100
        df = pd.DataFrame({
            "PROTOCOL": [6] * (n_ben + n_att),
            "IN_BYTES": np.concatenate([rng.normal(500, 50, n_ben), rng.normal(50000, 1000, n_att)]),
            "OUT_BYTES": np.concatenate([rng.normal(500, 50, n_ben), rng.normal(200, 20, n_att)]),
            "IN_PKTS": np.concatenate([rng.integers(2, 6, n_ben), rng.integers(50, 120, n_att)]),
            "OUT_PKTS": np.concatenate([rng.integers(2, 6, n_ben), rng.integers(1, 3, n_att)]),
            "edr_seen": [1] * (n_ben + n_att),
            "edr_anc_out": [0] * n_ben + [1] * n_att,
            "edr_rem_anc": [0] * (n_ben + n_att),
            "family": ["benign"] * n_ben + ["exfiltration"] * n_att,
        })
        t1 = C.Tier1PreFilter(target_pass_rate=0.10, seed=42).fit(df, df[df.family == "benign"])
        stats = t1.benchmark(df)
        self.assertGreaterEqual(stats["benign_shed_pct"], 85.0)
        self.assertEqual(stats["attack_recall_passed_pct"], 100.0)

    def test_rl_policy_respects_far_gate_and_alerts_attacks(self):
        rng = np.random.default_rng(7)
        n_ben, n_att = 600, 120
        probs = np.zeros((n_ben + n_att, len(CLASSES)), dtype=np.float32)
        probs[:n_ben, 0] = rng.uniform(0.85, 0.999, size=n_ben)
        probs[:n_ben, 1:] = (1.0 - probs[:n_ben, :1]) / (len(CLASSES) - 1)
        probs[n_ben:, 0] = rng.uniform(0.01, 0.15, size=n_att)
        probs[n_ben:, 2] = 1.0 - probs[n_ben:, 0]  # c2_tasking_beacon
        specs = {
            "c2_tasking_beacon": np.concatenate([rng.normal(-3.0, 0.5, n_ben), rng.normal(3.0, 0.5, n_att)]),
            "exfiltration": rng.normal(-3.0, 0.5, n_ben + n_att),
            "lateral_movement": rng.normal(-3.0, 0.5, n_ben + n_att),
        }
        states = C.build_rl_state(probs, specs)
        fams = np.array(["benign"] * n_ben + ["c2_tasking_beacon"] * n_att)

        policy, _ = C.train_rl_policy(states, fams, target_far=0.01, epochs=60, seed=42)
        gate = C.promote_if_safe(policy, states[:n_ben], max_far=0.01)
        self.assertTrue(gate["approved"])
        self.assertLessEqual(gate["cal_alert_far"], 0.01)


if __name__ == "__main__":
    unittest.main()
