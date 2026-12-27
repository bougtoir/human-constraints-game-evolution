"""Scientific reproducibility & canonical parity tests for the public repository."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import pandas as pd

from src.lud_semantic import parse_lud_ast

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
EXP = RES / "exported_tables"


def load_script14():
    spec = importlib.util.spec_from_file_location(
        "gate2_rf", ROOT / "scripts" / "14_gate2_rule_function_closure.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestPublicScientificReproduction(unittest.TestCase):
    def test_contextual_rubric_v2_semantics(self) -> None:
        mod = load_script14()
        toy = '(game "Toy" (equipment { (piece "King" Each (move Step (to if:(is Empty (to))))) }) (rules (play (forEach Piece)) (end (if (no Moves Next) (result Mover Win)))))'
        nodes, ok = parse_lud_ast(toy)
        self.assertTrue(ok)
        recs = []
        mod.walk_contextual(nodes[0], records=recs)
        sections = {r["section"] for r in recs}
        self.assertIn("equipment_move", sections)
        self.assertIn("play", sections)

    def test_closure_summary_and_fold_ledger_parity(self) -> None:
        s = json.loads((RES / "gate2_closure_summary.json").read_text(encoding="utf-8"))
        pb = json.loads((RES / "gate2_predictive_benchmark_summary.json").read_text(encoding="utf-8"))
        led = pd.read_csv(RES / "gate2_group_fold_ledger_539.csv")
        self.assertEqual(s["n_games_evaluated"], 539)
        self.assertEqual(s["parse_ok_count"], 539)
        self.assertEqual(len(led), 539)
        self.assertEqual(led["alpha_norm_fp16"].nunique(), 525)
        self.assertEqual(led["struct_tuple_key"].nunique(), 522)
        self.assertEqual(pb["official_ludii_concepts_benchmark"]["matched_n"], 235)
        self.assertEqual(pb["official_ludii_concepts_benchmark"]["unique_exact_fp_clusters_in_matched"], 228)
        # Zero group overlap across deterministic folds
        for grp_col, fold_col in (
            ("alpha_norm_fp16", "exact_fp_fold_539"),
            ("struct_tuple_key", "struct_tuple_fold_539"),
        ):
            self.assertTrue((led.groupby(grp_col)[fold_col].nunique() == 1).all())

    def test_exported_tables_and_manifest_hashes(self) -> None:
        for fname in (
            "Table_1_corpus_attrition.csv",
            "Table_2_ast_bf_correlations.csv",
            "Table_3_rubric_v2_and_collins.csv",
            "Table_4_grouped_cv_benchmarks.csv",
            "manuscript_reported_numbers.json",
        ):
            self.assertTrue((EXP / fname).exists(), f"Missing exported output: {fname}")

        manifest = json.loads((RES / "expected_analytical_replay_manifest.json").read_text(encoding="utf-8"))
        for rel, expected_sha in manifest["canonical_sha256"].items():
            actual_sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Hash mismatch for {rel}")

        if FIG.exists():
            for i in (1, 2, 3):
                for ext in ("png", "pdf", "svg"):
                    p = FIG / f"Figure_{i}.{ext}"
                    self.assertTrue(p.exists() and p.stat().st_size > 1000, f"Missing/empty {p}")


if __name__ == "__main__":
    unittest.main()
