import tempfile
import unittest

import numpy as np
import pandas as pd

from chainv2_moe.c2_cadence import C2CadenceSpecialist, build_cadence_features, extract_causal_pair_cadence


class C2CadenceTests(unittest.TestCase):
    def test_causal_no_future_leakage(self):
        df = pd.DataFrame({
            "IPV4_SRC_ADDR": ["10.20.0.22"] * 4,
            "IPV4_DST_ADDR": ["203.0.113.50"] * 4,
            "L4_DST_PORT": [8888] * 4,
            "FLOW_START": [100.0, 150.0, 200.0, 250.0],
            "IN_BYTES": [500, 510, 495, 505],
            "OUT_BYTES": [800, 810, 790, 805],
            "FLOW_DURATION_MILLISECONDS": [120, 125, 118, 122],
            "edr_seen": [0, 0, 0, 0],
            "edr_anc_out": [0, 0, 0, 0],
        })
        f1 = extract_causal_pair_cadence(df, window_s=600.0)
        df2 = df.copy()
        df2.loc[3, "IN_BYTES"] = 999999
        df2.loc[3, "FLOW_START"] = 400.0
        f2 = extract_causal_pair_cadence(df2, window_s=600.0)
        # Rows 0..2 must be bit-identical despite mutating future row 3
        np.testing.assert_allclose(f1[:3], f2[:3], atol=0.0)
        # Row 2 sees 3 periodic 50s flows -> gap_mean == 50.0, gap_cv == 0.0
        self.assertAlmostEqual(float(f1[2, 2]), 50.0, places=3)
        self.assertAlmostEqual(float(f1[2, 4]), 0.0, places=3)

    def test_specialist_separates_periodic_c2_from_bursty_benign(self):
        rng = np.random.default_rng(42)
        rows = []
        # Bursty benign HTTPS traffic (short random bursts + long idle gaps, varied byte sizes)
        t = 1000.0
        for i in range(400):
            t += float(rng.exponential(1.5)) if (i % 5 != 0) else float(rng.uniform(15.0, 45.0))
            rows.append({
                "IPV4_SRC_ADDR": f"10.20.0.{21 + (i % 4)}",
                "IPV4_DST_ADDR": "203.0.113.80",
                "L4_DST_PORT": 443,
                "PROTOCOL": 6,
                "FLOW_START": t,
                "IN_BYTES": float(rng.uniform(200, 50000)),
                "OUT_BYTES": float(rng.uniform(400, 120000)),
                "IN_PKTS": 12,
                "OUT_PKTS": 20,
                "FLOW_DURATION_MILLISECONDS": float(rng.uniform(20, 4000)),
                "edr_seen": 0,
                "edr_anc_out": 0,
                "edr_self_conns": 0,
                "y": 0,
            })
        # Periodic edr_seen=0 C2 beacons (every ~50s +/- 4s, uniform small payload)
        for host_i in range(4):
            t = 1000.0 + host_i * 7.0
            for _ in range(30):
                t += float(rng.uniform(46.0, 54.0))
                rows.append({
                    "IPV4_SRC_ADDR": f"10.20.0.{21 + host_i}",
                    "IPV4_DST_ADDR": "203.0.113.50",
                    "L4_DST_PORT": 8888,
                    "PROTOCOL": 6,
                    "FLOW_START": t,
                    "IN_BYTES": float(rng.normal(600, 30)),
                    "OUT_BYTES": float(rng.normal(900, 40)),
                    "IN_PKTS": 6,
                    "OUT_PKTS": 7,
                    "FLOW_DURATION_MILLISECONDS": float(rng.normal(120, 10)),
                    "edr_seen": 0,
                    "edr_anc_out": 0,
                    "edr_self_conns": 0,
                    "y": 1,
                })
        df = pd.DataFrame(rows)
        x = build_cadence_features(df, window_s=900.0)
        y = df["y"].to_numpy()
        ben_x = x[y == 0]
        c2_x = x[y == 1]

        spec = C2CadenceSpecialist(window_s=900.0, seed=42)
        meta = spec.fit(np.vstack([ben_x[:200], c2_x[:60]]), np.array([0] * 200 + [1] * 60), ben_x[200:], cal_q=0.99)
        self.assertLessEqual(meta["cal_far"], 0.02)

        with tempfile.TemporaryDirectory() as td:
            spec.save(td)
            reloaded = C2CadenceSpecialist.load(td)
            fl_c2, _ = reloaded.predict(c2_x[60:])
            fl_ben, _ = reloaded.predict(ben_x[200:])
            self.assertGreaterEqual(float(fl_c2.mean()), 0.85)
            self.assertLessEqual(float(fl_ben.mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
