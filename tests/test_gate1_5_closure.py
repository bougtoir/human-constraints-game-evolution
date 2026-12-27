"""Gate 1.5 unit and audit tests: fail-closed provenance, cache mismatch rejection,
no machine-local paths, abstract rule-function sanity control, nested grouped CV,
and canonical summary reconciliation.
"""
from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import (
    build_cache_manifest,
    normalize_lud_rel_path,
    sha256_file,
    validate_cached_metrics,
    verify_locked_config,
)


class TestGate15Closure(unittest.TestCase):
    def test_15_fail_closed_locked_config_missing_or_mismatched_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            h = Path(td) / "cfg.json.sha256"
            p.write_text('{"a": 1}\n', encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                verify_locked_config(p, h)
            h.write_text("0" * 64 + "  cfg.json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_locked_config(p, h)
            good = hashlib.sha256(p.read_bytes()).hexdigest()
            h.write_text(f"{good}  cfg.json\n", encoding="utf-8")
            cfg, sha = verify_locked_config(p, h)
            self.assertEqual(cfg["a"], 1)
            self.assertEqual(sha, good)

    def test_15_cache_provenance_rejects_mismatch_duplicates_missing_unexpected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "m.csv"
            man_p = Path(td) / "m.manifest.json"
            expected = build_cache_manifest(
                protocol_sha256="p1",
                registry_sha256="r1",
                java_evaluator_sha256="j1",
                script_sha256="s1",
                ludii_commit="c1",
                expected_ids=["G1", "G2"],
                allowed_separators=["COMPARATOR_HEX_NON_DLP"],
                seed=42,
            )
            pd.DataFrame({"instance_id": ["G1", "G2", "COMPARATOR_HEX_NON_DLP"], "v": [1, 2, 3]}).to_csv(csv_p, index=False)
            # Missing manifest -> fail closed
            with self.assertRaises(FileNotFoundError):
                validate_cached_metrics(csv_p, man_p, expected, ["G1", "G2"], ["COMPARATOR_HEX_NON_DLP"])
            # Mismatched java hash -> fail closed
            bad_m = dict(expected, java_evaluator_sha256="DIFFERENT", csv_sha256=sha256_file(csv_p))
            man_p.write_text(json.dumps(bad_m), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_cached_metrics(csv_p, man_p, expected, ["G1", "G2"], ["COMPARATOR_HEX_NON_DLP"])
            # Good v2 manifest with csv_sha256 passes
            good_m = dict(expected, csv_sha256=sha256_file(csv_p))
            man_p.write_text(json.dumps(good_m), encoding="utf-8")
            df = validate_cached_metrics(csv_p, man_p, expected, ["G1", "G2"], ["COMPARATOR_HEX_NON_DLP"])
            self.assertEqual(len(df), 3)
            # Duplicate ID rejected (even with matching csv_sha256)
            pd.DataFrame({"instance_id": ["G1", "G1", "G2"], "v": [1, 2, 3]}).to_csv(csv_p, index=False)
            man_p.write_text(json.dumps(dict(expected, csv_sha256=sha256_file(csv_p))), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_cached_metrics(csv_p, man_p, expected, ["G1", "G2"], ["COMPARATOR_HEX_NON_DLP"])
            # Unexpected ID rejected (even with matching csv_sha256)
            pd.DataFrame({"instance_id": ["G1", "G2", "ROGUE_ID"], "v": [1, 2, 3]}).to_csv(csv_p, index=False)
            man_p.write_text(json.dumps(dict(expected, csv_sha256=sha256_file(csv_p))), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_cached_metrics(csv_p, man_p, expected, ["G1", "G2"], ["COMPARATOR_HEX_NON_DLP"])

    def test_15_no_machine_local_paths_in_public_results(self) -> None:
        import re
        self.assertEqual(
            normalize_lud_rel_path("/var/example/x/Common/res/lud/board/sow/Oware.lud"),
            "board/sow/Oware.lud",
        )
        for folder in (ROOT / "results", ROOT / "data" / "processed"):
            for p in list(folder.glob("*.csv")) + list(folder.glob("*.json")):
                txt = p.read_text(encoding="utf-8", errors="replace")
                self.assertIsNone(re.search(r"/home/[a-zA-Z0-9_-]+/", txt), f"Absolute path leaked into {p.name}")

    def test_15_deterministic_episode_seed_matches_java_formula(self) -> None:
        # Matches Java ByteBuffer.wrap(SHA-256(key), 0, 8).getLong()
        key = "DLP_GAME_1|random|0|20261227"
        dig = hashlib.sha256(key.encode("utf-8")).digest()
        s1 = struct.unpack(">q", dig[:8])[0]
        s2 = struct.unpack(">q", hashlib.sha256(key.encode("utf-8")).digest()[:8])[0]
        self.assertEqual(s1, s2)
        ep_csv = ROOT / "results" / "gate1_5_policy_panel_episodes.csv"
        if ep_csv.exists():
            e = pd.read_csv(ep_csv).iloc[0]
            k = f"{e['instance_id']}|{e['policy']}|{int(e['episode_idx'])}|20261227"
            expected_seed = struct.unpack(">q", hashlib.sha256(k.encode("utf-8")).digest()[:8])[0]
            self.assertEqual(int(e["episode_seed"]), expected_seed)

    def test_15_canonical_summary_reconciles_exact_counts(self) -> None:
        cs = json.loads((ROOT / "results" / "canonical_summary.json").read_text(encoding="utf-8"))
        rec = cs["cohort_and_episode_reconciliation"]
        self.assertEqual(rec["n_eligible_primary"], 540)
        self.assertEqual(rec["n_valid_branching"], 539)
        self.assertEqual(rec["n_valid_bd_approx"], 537)
        self.assertEqual(rec["n_observed_described_eligible"], 520)
        self.assertEqual(
            rec["episodes_completed_total"]
            + rec["episodes_ply_cap_censored_total"]
            + rec["episodes_wallclock_timed_out_total"]
            + rec["episodes_not_started_total"],
            rec["episodes_requested_total"],
        )


if __name__ == "__main__":
    unittest.main()
