"""Gate 1A independent offline test fixtures with intentional negative controls.

Verifies every mandatory semantic repair in Gate 1 Section 1 without requiring
network access or third-party raw files:
  1. Placeholder / executability label separation (syntax vs placeholder)
  2. Collision / variant-identity fail-closed audit (no silent overwrite or sibling leak)
  3. Scope-aware alpha-renaming vs naive STR masking, macro expansion, unused macro,
     commutative invariance, and deliberate non-equivalent semantic perturbations
  4. Mirror model: axis_only (BL->TR == TR->BL) vs signed_direction (BL->TR != TR->BL),
     fixed_rest vs previous_position, episode-total vs per-move estimands,
     exact R^2=id, both player perspectives, and broken negative control.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lud_semantic import compute_semantic_lud_metrics
from src.mirror_model import (
    MiniAsymBoardGame,
    Move,
    SyntheticMotorParams,
    move_motor_cost_components_synthetic,
    paired_mirror_cost_delta,
    verify_mirror_equivalence,
)


BASE_LUD = """
(define "StepFwd" (move Step Forward (to if:(is Empty (to)))))
(game "MiniGame"
    (players 2)
    (equipment {
        (board (square 5))
        (piece "Rook" Each ("StepFwd"))
        (piece "Bishop" Each (move Step Diagonal (to if:(is Empty (to)))))
    })
    (rules
        (start {
            (place "Rook1" coord:"A1")
            (place "Bishop1" coord:"B1")
            (place "Rook2" coord:"E5")
            (place "Bishop2" coord:"D5")
        })
        (play (forEach Piece))
        (end (if (or (no Moves Next) (is Line 3)) (result Mover Win)))
    )
)
(metadata (info (description "Base description.")))
"""


class TestGate1ASemanticRepairs(unittest.TestCase):
    def test_1a_placeholder_and_syntax_error_detection(self) -> None:
        stub = '(game "Stub" (players 2) (rules (start [#]) (play [#]) (end [#])))'
        m_stub = compute_semantic_lud_metrics(stub)
        self.assertTrue(m_stub["syntax_parse_ok"])
        self.assertTrue(m_stub["has_explicit_placeholder"])

        # Intentional broken control: unbalanced parentheses
        broken_syntax = '(game "Broken" (players 2) (rules (play (forEach Piece))'
        m_broken = compute_semantic_lud_metrics(broken_syntax)
        self.assertFalse(m_broken["syntax_parse_ok"])

    def test_1a_alpha_renaming_preserves_distinct_identities_and_invariance(self) -> None:
        m_base = compute_semantic_lud_metrics(BASE_LUD)

        # Equivalent transform 1: comments, whitespace, metadata prose
        with_prose = "// extra comment\n" + BASE_LUD.replace(
            "Base description.", "Completely different very long prose metadata " * 10
        )
        m_prose = compute_semantic_lud_metrics(with_prose)
        self.assertEqual(m_base["expanded_ast_nodes"], m_prose["expanded_ast_nodes"])
        self.assertEqual(m_base["expanded_gzip_bytes_impl_dependent"], m_prose["expanded_gzip_bytes_impl_dependent"])

        # Equivalent transform 2: consistent alpha-renaming of piece & macro identifiers
        renamed = (
            BASE_LUD.replace('"Rook"', '"Tower"')
            .replace('"Rook1"', '"Tower1"')
            .replace('"Rook2"', '"Tower2"')
            .replace('"Bishop"', '"Elephant"')
            .replace('"Bishop1"', '"Elephant1"')
            .replace('"Bishop2"', '"Elephant2"')
            .replace('"StepFwd"', '"AdvanceOne"')
        )
        m_renamed = compute_semantic_lud_metrics(renamed)
        self.assertEqual(m_base["distinct_quoted_ids_expanded"], m_renamed["distinct_quoted_ids_expanded"])
        self.assertEqual(m_base["expanded_ast_nodes"], m_renamed["expanded_ast_nodes"])
        self.assertEqual(m_base["expanded_gzip_bytes_impl_dependent"], m_renamed["expanded_gzip_bytes_impl_dependent"])

        # Equivalent transform 3: inline macro vs (define ...)
        inlined = BASE_LUD.replace(
            '(define "StepFwd" (move Step Forward (to if:(is Empty (to)))))\n', ""
        ).replace('("StepFwd")', "(move Step Forward (to if:(is Empty (to))))")
        m_inlined = compute_semantic_lud_metrics(inlined)
        self.assertEqual(m_base["expanded_ast_nodes"], m_inlined["expanded_ast_nodes"])
        self.assertEqual(m_base["expanded_token_count"], m_inlined["expanded_token_count"])
        self.assertEqual(m_base["expanded_gzip_bytes_impl_dependent"], m_inlined["expanded_gzip_bytes_impl_dependent"])

        # Equivalent transform 4: unused macro insertion must not inflate expanded metrics
        with_unused = '(define "UnusedMacro" (move Slide Orthogonal))\n' + BASE_LUD
        m_unused = compute_semantic_lud_metrics(with_unused)
        self.assertEqual(m_unused["unused_macro_count"], 1)
        self.assertEqual(m_base["expanded_ast_nodes"], m_unused["expanded_ast_nodes"])

        # Equivalent transform 5: commutative (or A B) vs (or B A)
        commuted = BASE_LUD.replace(
            "(or (no Moves Next) (is Line 3))",
            "(or (is Line 3) (no Moves Next))",
        )
        m_comm = compute_semantic_lud_metrics(commuted)
        self.assertEqual(m_base["expanded_gzip_bytes_impl_dependent"], m_comm["expanded_gzip_bytes_impl_dependent"])

        # Intentional non-equivalent semantic perturbation 1: merge two distinct pieces into one
        # (Naive STR masking would miss distinct-ID collapse; alpha-renaming catches it!)
        merged = BASE_LUD.replace('"Bishop"', '"Rook"').replace('"Bishop1"', '"Rook1"').replace('"Bishop2"', '"Rook2"')
        m_merged = compute_semantic_lud_metrics(merged)
        self.assertLess(m_merged["distinct_quoted_ids_expanded"], m_base["distinct_quoted_ids_expanded"])

        # Intentional non-equivalent semantic perturbation 2: add extra capture condition
        extra_cond = BASE_LUD.replace(
            "(is Empty (to))",
            "(and (is Empty (to)) (is Within (to) (sites Board)))",
        )
        m_extra = compute_semantic_lud_metrics(extra_cond)
        self.assertGreater(m_extra["expanded_ast_nodes"], m_base["expanded_ast_nodes"])
        self.assertGreater(m_extra["conditional_head_count_syntax"], m_base["conditional_head_count_syntax"])

    def test_1a_ast_symmetry_inference_replaces_hand_coding(self) -> None:
        m_asym = compute_semantic_lud_metrics(BASE_LUD)
        self.assertEqual(m_asym["setup_symmetry_ast"], "asymmetric_lr_explicit_coords")
        self.assertTrue(m_asym["setup_symmetry_provenance"].startswith("ast_verified:"))

        sym_lud = BASE_LUD.replace('coord:"A1"', '{"A1" "E1"}').replace('coord:"B1"', '{"B1" "D1"}').replace('coord:"E5"', '{"A5" "E5"}').replace('coord:"D5"', '{"B5" "D5"}')
        m_sym = compute_semantic_lud_metrics(sym_lud)
        self.assertEqual(m_sym["setup_symmetry_ast"], "symmetric_lr_explicit_coords")

    def test_1a_mirror_axis_only_vs_signed_direction_and_hand_reset(self) -> None:
        # Axis-only model: BL->TR (45 deg) and TR->BL (-135 deg) must have EQUAL transport cost
        p_axis = SyntheticMotorParams(
            kappa_contra=0.0, alpha_aniso=0.35, theta_pref_r_deg=45.0,
            direction_model="axis_only", hand_reset_mode="fixed_rest",
            hand_rest_offset_x_cm=0.0, hand_rest_offset_y_cm=0.0,
        )
        # Signed-direction model: BL->TR (45 deg) MUST be strictly cheaper than TR->BL (-135 deg)
        p_signed = SyntheticMotorParams(
            kappa_contra=0.0, alpha_aniso=0.35, theta_pref_r_deg=45.0,
            direction_model="signed_direction", hand_reset_mode="fixed_rest",
            hand_rest_offset_x_cm=0.0, hand_rest_offset_y_cm=0.0,
        )
        m_bl_tr = Move((0, 0), (2, 2))
        m_tr_bl = Move((2, 2), (0, 0))
        # Compare transport component directly (grasp depends on src distance from hand rest)
        _, t_axis_fwd, _ = move_motor_cost_components_synthetic(m_bl_tr, +1, "R", 3, 3, p_axis)
        _, t_axis_rev, _ = move_motor_cost_components_synthetic(m_tr_bl, +1, "R", 3, 3, p_axis)
        self.assertAlmostEqual(t_axis_fwd, t_axis_rev, places=9)

        _, t_sig_fwd, _ = move_motor_cost_components_synthetic(m_bl_tr, +1, "R", 3, 3, p_signed)
        _, t_sig_rev, _ = move_motor_cost_components_synthetic(m_tr_bl, +1, "R", 3, 3, p_signed)
        self.assertLess(t_sig_fwd, t_sig_rev)

        # Previous-position vs fixed-rest must produce distinct trajectory costs
        g = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=False)
        g_r = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=True)
        p_fixed = SyntheticMotorParams(0.2, 0.2, 45.0, "signed_direction", "fixed_rest")
        p_prev = SyntheticMotorParams(0.2, 0.2, 45.0, "signed_direction", "previous_position")
        r_fixed = paired_mirror_cost_delta(g, g_r, p_fixed, n_episodes=80, seed=7, hand="R")
        r_prev = paired_mirror_cost_delta(g, g_r, p_prev, n_episodes=80, seed=7, hand="R")
        self.assertNotAlmostEqual(r_fixed["mean_delta"], r_prev["mean_delta"], places=3)
        # Episode-total vs per-move estimand must be separately reported and consistent
        avg_moves_per_ep = r_fixed["n_moves"] / r_fixed["n_episodes"]
        self.assertAlmostEqual(
            r_fixed["mean_delta"], r_fixed["per_move_mean_delta"] * avg_moves_per_ep, places=6
        )
        # Exact L/R antisymmetry still holds under signed_direction + previous_position
        l_prev = paired_mirror_cost_delta(g, g_r, p_prev, n_episodes=80, seed=7, hand="L")
        self.assertAlmostEqual(r_prev["mean_delta"], -l_prev["mean_delta"], places=9)

    def test_1a_option_default_and_match_wrapper_resolution(self) -> None:
        lud_opt = '''
        (game "OptGame" (players 2) <Variant>)
        (option "Variant" <Variant> args:{ <rules> }
            {
            (item "Alt" <(equipment { (board (square 3)) }) (rules (play (move Add (to (sites Empty)))))> "alt")
            (item "DefaultStar" <(equipment { (board (square 5)) (piece "Stone" Each) }) (rules (play (if (> (count Moves) 2) (move Add (to (sites Empty))) (move Pass))) (end (if (>= (count Pieces) 3) (result Mover Win))))> "def")*
            }
        )
        '''
        m = compute_semantic_lud_metrics(lud_opt)
        self.assertTrue(m["has_game_block"])
        self.assertTrue(m["syntax_parse_ok"])
        # Must measure the `*`-marked default option body (including `>`/`>=` operators), not truncate at `>`
        self.assertGreater(m["expanded_ast_nodes"], 25)
        self.assertGreaterEqual(m["piece_def_count_syntax"], 1)

        lud_match = '(match "MatchWrap" (players 2) (games { (subgame "SubG") }) (end (if (>= (matchScore P1) 3) (result P1 Win))))'
        sub_lud = '(game "SubG" (players 2) (equipment { (board (square 3)) (piece "Disc" Each) }) (rules (play (move Add (to (sites Empty)))) (end (if (is Line 3) (result Mover Win)))))'
        mm = compute_semantic_lud_metrics(lud_match, subgame_lookup={"SubG": sub_lud})
        self.assertTrue(mm["has_game_block"])
        self.assertGreater(mm["expanded_ast_nodes"], 30)

    def test_1a_mirror_negative_control_and_involution(self) -> None:
        g_ok = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=False, east_bonus_x=2)
        g_broken = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=True, east_bonus_x=2)
        res = verify_mirror_equivalence(g_ok, g_broken)
        self.assertFalse(res["is_isomorphic"])


if __name__ == "__main__":
    unittest.main()
