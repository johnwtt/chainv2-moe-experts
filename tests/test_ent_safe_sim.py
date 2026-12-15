import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import ent_safe_sim as S


class SafeSimTests(unittest.TestCase):
    def test_guardrail_allows_sandbox_ips_only(self):
        S.verify_sandbox_ips("10.20.0.24", "203.0.113.80", "10.99.0.10")
        with self.assertRaises(ValueError):
            S.verify_sandbox_ips("8.8.8.8")
        with self.assertRaises(ValueError):
            S.verify_sandbox_ips("192.168.1.1")

    def test_verify_prepared_capture_rejects_dead_edr(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lab_flows.csv"
            pd.DataFrame({
                "Scenario": ["benign"] * 10,
                "edr_seen": [0] * 10,
            }).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                S.verify_prepared_capture(str(p), min_edr_seen=0.45)

    def test_verify_prepared_capture_accepts_healthy_edr(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lab_flows.csv"
            pd.DataFrame({
                "Scenario": ["benign"] * 10,
                "edr_seen": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            }).to_csv(p, index=False)
            res = S.verify_prepared_capture(str(p), min_edr_seen=0.45)
            self.assertEqual(res["benign_edr_seen"], 0.6)

    def test_preflight_fails_when_no_edr_container_up(self):
        class FakeProc:
            stdout = ""
            stderr = ""
            returncode = 0

        with patch("ent_safe_sim.EC.sh", return_value=FakeProc()):
            with self.assertRaises(RuntimeError):
                S.verify_edr_live()

    def test_replicated_methods_enforce_sandbox_and_structure(self):
        ftp_cmd = S.build_ftp_upload_cmd("10.20.0.11")
        self.assertIn("ftp://10.20.0.11/sim_ftp.bin", ftp_cmd)
        with self.assertRaises(ValueError):
            S.build_ftp_upload_cmd("8.8.8.8")

        hop_cmd = S.build_multi_hop_transfer_cmd([21, 22, 24])
        self.assertIn("10.20.0.21", hop_cmd)
        self.assertIn("10.20.0.24", hop_cmd)
        with self.assertRaises(ValueError):
            S.build_multi_hop_transfer_cmd([21], lan_prefix="192.168.1")

    def test_watchdog_catches_non_sandbox_egress(self):
        class FakeProc:
            returncode = 0
            stdout = "ESTAB 0 0 10.20.0.21:45678 10.20.0.10:443\n"
            stderr = ""

        wd = S.SandboxWatchdog(["ent-ws21"])
        with patch("ent_safe_sim.EC.sh", return_value=FakeProc()):
            wd.check_once()

        FakeProc.stdout = "ESTAB 0 0 10.20.0.21:45678 1.1.1.1:443\n"
        with patch("ent_safe_sim.EC.sh", return_value=FakeProc()):
            with self.assertRaises(ValueError):
                wd.check_once()

    def test_round_budget_10_to_1_at_1m(self):
        b_round, a_round = S.compute_round_budget(target_benign=1_000_000, ratio=10.0, rounds=20)
        self.assertEqual(b_round, 50_000)
        self.assertEqual(a_round, 5_000)

        auth_cmd = S.build_auth_burst_cmd("10.20.0.10", attempts=10)
        self.assertIn("labuser@10.20.0.10", auth_cmd)
        with self.assertRaises(ValueError):
            S.build_auth_burst_cmd("8.8.8.8", attempts=5)

    def test_all_c2_related_profiles_enforce_sandbox_and_modes(self):
        for mode in ("heartbeat", "slow_jitter", "phish_dropper", "tasking_collect", "dmz_implant"):
            script = S.build_c2_beacon_script("203.0.113.80", port=8443, cycles=2, mode=mode, post_bytes=256)
            self.assertIn("203.0.113.80:8443", script)
            with self.assertRaises(ValueError):
                S.build_c2_beacon_script("8.8.8.8", mode=mode)

        php_script = S.build_c2_beacon_php_script("203.0.113.81", port=8443, cycles=2, mode="dmz_implant", post_bytes=128)
        self.assertIn("https://203.0.113.81:8443/", php_script)
        with self.assertRaises(ValueError):
            S.build_c2_beacon_php_script("8.8.8.8", mode="dmz_implant")

        dns_cmd = S.build_dns_covert_c2_cmd("203.0.113.53", queries=4)
        self.assertIn("203.0.113.53", dns_cmd)
        with self.assertRaises(ValueError):
            S.build_dns_covert_c2_cmd("1.1.1.1")

        piv_cmd = S.build_c2_pivot_relay_cmd(24, target_ip="10.20.0.10")
        self.assertIn("10.20.0.24", piv_cmd)
        self.assertIn("10.20.0.10", piv_cmd)
        with self.assertRaises(ValueError):
            S.build_c2_pivot_relay_cmd(24, target_ip="8.8.8.8")

        # IPv4-mapped IPv6 sandbox addresses from dual-stack `ss -tnH` must pass
        S.verify_sandbox_ips("::ffff:203.0.113.103")
        self.assertEqual(S.parse_remote_ips_from_ss("ESTAB 0 0 ::ffff:203.0.113.80:443 ::ffff:203.0.113.103:51234\n"), ["203.0.113.103"])

        exf = S.build_c2_exfiltration_cmds("203.0.113.81", dns_ip="10.20.0.53", ftp_ip="10.20.0.11", size_bytes=1024, chunk_bytes=512)
        self.assertEqual(set(exf.keys()), {"exf_http_post", "exf_https_tls", "exf_dns_tunnel", "exf_scp_archive", "exf_ftp_upload"})
        self.assertIn("www.example.com:443:203.0.113.81", exf["exf_https_tls"])
        with self.assertRaises(ValueError):
            S.build_c2_exfiltration_cmds("8.8.8.8")


if __name__ == "__main__":
    unittest.main()
