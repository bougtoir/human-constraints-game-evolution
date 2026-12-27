"""Unit and property tests for Gate 0 DLP parser, mirror bijection R, and metrics.

Runnable with either `python3 -m unittest discover -s tests -v` or `pytest`.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dlp_parser import extract_lud_section, strip_lud_comments, tokenize_lud
from src.mirror_model import (
    MiniAsymBoardGame,
    Move,
    SyntheticMotorParams,
    minimax_value,
    move_motor_cost_synthetic,
    paired_mirror_cost_delta,
    verify_mirror_equivalence,
)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit_mod = _load_module(ROOT / "scripts" / "02_audit_dlp_database.py", "audit_mod")
pilot_mod = _load_module(ROOT / "scripts" / "03_run_pilot_metrics.py", "pilot_mod")


class TestGate0MirrorAndMetrics(unittest.TestCase):
    def test_signed_year_known_and_boundary(self):
        self.assertEqual(audit_mod.signed_year("2592-01-01", "1"), -2592)
        self.assertEqual(audit_mod.signed_year("1694-01-01", "0"), 1694)
        self.assertIsNone(audit_mod.signed_year("0000-00-00", "0"))
        self.assertIsNone(audit_mod.signed_year(None, "0"))
        self.assertIsNone(audit_mod.signed_year("", "1"))

    def test_lud_comment_stripping_and_section_extraction(self):
        sample = '''
        // header comment
        (game "Toy"
          (players {(player N) (player S)})
          (equipment { (board (square 3)) /* inline */ (piece "K" Each) })
          (rules (start (place "K1" 0)) (play (move Step)) (end (if (no Moves) (result Mover Loss))))
        )
        '''
        clean = strip_lud_comments(sample)
        self.assertNotIn("//", clean)
        self.assertNotIn("/*", clean)
        self.assertEqual(audit_mod.parse_lud_players(clean), 2)
        self.assertEqual(extract_lud_section(sample, "start"), '(start (place "K1" 0))')
        self.assertIsNone(extract_lud_section(sample, "nonexistent"))
        toks = tokenize_lud('(game "A B" (players 2))')
        self.assertEqual(toks, ["(", "game", '"A B"', "(", "players", "2", ")", ")"])

    def test_mirror_involution_R_squared_is_identity(self):
        g = MiniAsymBoardGame(width=3, height=3, max_plies=3)
        s0 = g.initial_state()
        self.assertEqual(g.mirror_state(g.mirror_state(s0)), s0)
        for m in g.legal_moves(s0):
            self.assertEqual(g.mirror_move(g.mirror_move(m)), m)
            self.assertEqual(g.mirror_coord(g.mirror_coord(m.src)), m.src)

    def test_exact_mirror_equivalence_and_minimax_invariance(self):
        g = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=False)
        g_r = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=True)
        res = verify_mirror_equivalence(g, g_r)
        self.assertTrue(res["is_isomorphic"])
        self.assertGreater(res["reachable_states"], 50)
        self.assertEqual(minimax_value(g), minimax_value(g_r))

    def test_asymmetric_rule_properly_mirrored_vs_intentional_negative_control(self):
        g_asym = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=False, east_bonus_x=2)
        g_asym_ok = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=True, east_bonus_x=0)
        self.assertTrue(verify_mirror_equivalence(g_asym, g_asym_ok)["is_isomorphic"])

        # Intentional negative control: setup mirrored, board-frame rule NOT mirrored
        g_asym_broken = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=True, east_bonus_x=2)
        broken = verify_mirror_equivalence(g_asym, g_asym_broken)
        self.assertFalse(broken["is_isomorphic"])
        self.assertEqual(broken["reason"], "legal_move_bijection_failed")

    def test_isotropic_zero_delta_and_exact_hand_antisymmetry(self):
        g = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=False)
        g_r = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=True)

        iso_params = SyntheticMotorParams(
            kappa_contra=0.0,
            alpha_aniso=0.0,
            theta_pref_r_deg=45.0,
            hand_rest_offset_x_cm=0.0,
        )
        res_iso = paired_mirror_cost_delta(g, g_r, iso_params, n_episodes=50, seed=123, hand="R")
        self.assertLess(abs(res_iso["mean_delta"]), 1e-12)

        asym_params = SyntheticMotorParams(kappa_contra=0.25, alpha_aniso=0.30, theta_pref_r_deg=45.0)
        res_r = paired_mirror_cost_delta(g, g_r, asym_params, n_episodes=100, seed=7, hand="R")
        res_l = paired_mirror_cost_delta(g, g_r, asym_params, n_episodes=100, seed=7, hand="L")
        self.assertTrue(math.isclose(res_r["mean_delta"], -res_l["mean_delta"], rel_tol=1e-9, abs_tol=1e-9))

        m = Move((0, 0), (2, 2))
        mr = g.mirror_move(m)
        c_r = move_motor_cost_synthetic(m, +1, "R", 3, 3, asym_params)
        c_l = move_motor_cost_synthetic(mr, +1, "L", 3, 3, asym_params)
        self.assertTrue(math.isclose(c_r, c_l, rel_tol=1e-12, abs_tol=1e-12))

    def test_lud_proxy_invariance_and_stub_detection(self):
        base = '''
        (game "Toy"
          (players 2)
          (equipment { (board (square 3)) (piece "A" Each) })
          (rules (play (move Step)) (end (if (no Moves) (result Mover Loss))))
          (metadata (info (description "Short")))
        )
        '''
        perturbed = '''
        // Extra comment
        (game   "RenamedToy"
          (players 2)
          (equipment {   (board (square 3)) /* comment */ (piece "RenamedPiece" Each) })
          (rules (play (move Step)) (end (if (no Moves) (result Mover Loss))))
          (metadata (info (description "Much much longer prose description that should not inflate rule complexity")))
        )
        '''
        p1 = pilot_mod.compute_lud_structural_proxies(base)
        p2 = pilot_mod.compute_lud_structural_proxies(perturbed)
        self.assertNotEqual(p1["raw_bytes"], p2["raw_bytes"])
        self.assertEqual(p1["rule_token_count"], p2["rule_token_count"])
        self.assertEqual(p1["rule_gzip_bytes"], p2["rule_gzip_bytes"])
        self.assertEqual(p1["unique_ludeme_count"], p2["unique_ludeme_count"])
        self.assertEqual(p1["piece_type_defs"], p2["piece_type_defs"])
        self.assertEqual(p1["has_incomplete_placeholder"], "false")

        stub = '(game "Stub" (players 2) (rules (start [#]) (play [#]) (end [#])))'
        self.assertEqual(pilot_mod.compute_lud_structural_proxies(stub)["has_incomplete_placeholder"], "true")


if __name__ == "__main__":
    unittest.main()
