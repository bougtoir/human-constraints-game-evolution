#!/usr/bin/env python3
"""Run Gate 0C/0D pilot extraction, metrics, synthetic mirror sensitivity, and figures.

Strictly separates:
  1. Real DLP .lud structural proxies -> results/pilot_lud_metrics.csv & results/dlp_2p_corpus_summary.csv
  2. Literature computational-complexity anchors (clearly tagged) -> merged for H5 diagnostic
  3. Synthetic Gate 0C mirror-pair motor sensitivity -> results/synthetic_mirror_sensitivity.csv

Generates figures:
  - figures/fig1_pilot_cognitive_vs_computational.png
  - figures/fig2_synthetic_mirror_sensitivity.png
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dlp_parser import extract_lud_section, strip_lud_comments, tokenize_lud
from src.mirror_model import (
    MiniAsymBoardGame,
    SyntheticMotorParams,
    minimax_value,
    paired_mirror_cost_delta,
    verify_mirror_equivalence,
)

RAW_GAMES = ROOT / "data" / "raw" / "dlp_gamedatabase" / "games"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# Literature-anchored log10(state-space complexity) benchmarks for H5 pilot diagnostic
# Sources: Allis (1994), Shannon (1950), van Opheusden et al. (2023), Tromp/standard game-complexity literature.
# Clearly labeled as literature benchmarks (NOT computed by Ludii playouts in Gate 0).
LITERATURE_STATE_SPACE_LOG10: dict[str, tuple[float, str]] = {
    "Go": (170.0, "Tromp & Farnebäck / Allis 1994 (19x19 ~10^170)"),
    "Shogi": (71.0, "Allis 1994 / standard estimate (~10^71)"),
    "Xiangqi": (40.0, "Allis 1994 / standard estimate (~10^40)"),
    "Chess": (44.0, "Shannon 1950 / Allis 1994 (~10^44 reachable)"),
    "Hex": (56.0, "11x11 Hex upper-bound/reachable (~10^56)"),
    "English Draughts": (20.7, "Allis 1994 / Schaeffer (~5x10^20)"),
    "Oware": (11.6, "Allis 1994 Awari (~8.89x10^11; separate sowing stratum)"),
    "Nine Men's Morris": (10.0, "Allis 1994 (~10^10)"),
}

# Initial-setup horizontal symmetry classification (verified from rules / .lud inspection)
PILOT_SETUP_SYMMETRY: dict[str, str] = {
    "Shogi": "asymmetric_lr",
    "Chu Shogi": "asymmetric_lr",
    "Chess": "asymmetric_lr",
    "Makruk": "asymmetric_lr",
    "Xiangqi": "symmetric_lr",
    "Go": "empty_symmetric",
    "English Draughts": "symmetric_lr",
    "Oware": "symmetric_lr",
    "Hnefatafl": "symmetric_lr_asymmetric_roles",
    "Nine Men's Morris": "empty_symmetric",
    "Alquerque": "symmetric_lr",
    "Hex": "empty_symmetric",
}


def compute_lud_structural_proxies(lud_text: str) -> dict[str, object]:
    """Compute structural cognitive-load proxies from a .lud file.

    Explicitly separates raw size from normalized token/compression metrics.
    """
    clean = strip_lud_comments(lud_text)
    tokens = tokenize_lud(lud_text)
    # Normalize quoted strings to a canonical placeholder so prose/metadata doesn't inflate token counts
    norm_tokens = ['"STR"' if t.startswith('"') else t for t in tokens]
    # Remove metadata section if present for pure rule-structure measurement
    meta_sec = extract_lud_section(clean, "metadata")
    rule_only_text = clean.replace(meta_sec, "") if meta_sec else clean
    rule_tokens = tokenize_lud(rule_only_text)
    rule_norm_tokens = ['"STR"' if t.startswith('"') else t for t in rule_tokens]

    # Ludeme heads: token immediately following '('
    ludeme_heads = [
        rule_norm_tokens[i + 1]
        for i in range(len(rule_norm_tokens) - 1)
        if rule_norm_tokens[i] == "(" and rule_norm_tokens[i + 1] not in ("(", ")", "{", "}")
    ]
    unique_ludemes = sorted(set(ludeme_heads))

    # Piece definitions inside (equipment ...)
    equip_sec = extract_lud_section(clean, "equipment") or ""
    piece_defs = len(re.findall(r"\(\s*piece\s+\"", equip_sec))
    has_hand = bool(re.search(r"\(\s*hand\b", equip_sec))
    has_orientation = bool(re.search(r"\b(Forward|Backward|Leftward|Rightward|N|S|E|W)\b", rule_only_text))

    # Conditional / exception proxies
    n_conditionals = sum(1 for h in ludeme_heads if h in ("if", "or", "and", "not", "forEach", "priority"))
    n_rulesets = len(re.findall(r'\(\s*ruleset\s+"', clean))

    # Compressed length of normalized rule-only token stream (MDL structural proxy)
    norm_stream = " ".join(rule_norm_tokens).encode("utf-8")
    gzip_bytes = len(gzip.compress(norm_stream, compresslevel=9))
    compression_ratio = round(gzip_bytes / max(1, len(norm_stream)), 4)

    return {
        "has_incomplete_placeholder": str("[#]" in clean).lower(),
        "raw_bytes": len(lud_text.encode("utf-8")),
        "rule_token_count": len(rule_norm_tokens),
        "ludeme_call_count": len(ludeme_heads),
        "unique_ludeme_count": len(unique_ludemes),
        "rule_norm_bytes": len(norm_stream),
        "rule_gzip_bytes": gzip_bytes,
        "compression_ratio": compression_ratio,
        "piece_type_defs": piece_defs,
        "conditional_ludeme_count": n_conditionals,
        "has_offboard_hand": str(has_hand).lower(),
        "has_directional_orientation": str(has_orientation).lower(),
        "embedded_rulesets": n_rulesets,
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pilot .lud structural proxies (REAL DATA)
    pilot_csv = PROC_DIR / "pilot_sample.csv"
    with pilot_csv.open(encoding="utf-8") as f:
        pilot_rows = list(csv.DictReader(f))

    pilot_metric_rows = []
    for row in pilot_rows:
        gname = row["pilot_game"]
        lud_rel = row["lud_rel_path"]
        lud_path = RAW_GAMES / lud_rel
        text = lud_path.read_text(encoding="utf-8", errors="replace")
        proxies = compute_lud_structural_proxies(text)
        lit_val, lit_src = LITERATURE_STATE_SPACE_LOG10.get(gname, (None, "not_benchmarked_in_gate0"))
        pilot_metric_rows.append(
            {
                "data_origin": "REAL_DLP_LUD",
                "pilot_game": gname,
                "family_stratum": row["family_stratum"],
                "equipment_stratum": row["equipment_stratum"],
                "setup_lr_symmetry": PILOT_SETUP_SYMMETRY.get(gname, "unknown"),
                **proxies,
                "lit_state_space_log10": "" if lit_val is None else lit_val,
                "lit_state_space_source": lit_src,
            }
        )

    out_pilot = RES_DIR / "pilot_lud_metrics.csv"
    with out_pilot.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pilot_metric_rows[0].keys()))
        w.writeheader()
        w.writerows(pilot_metric_rows)

    # 2. Representation-sensitivity test on Shogi.lud (comments/whitespace invariance)
    shogi_text = (RAW_GAMES / "lud" / "Shogi.lud").read_text(encoding="utf-8")
    p_orig = compute_lud_structural_proxies(shogi_text)
    shogi_perturbed = "// injected comment\n\n" + shogi_text.replace("  ", "    ") + "\n/* trailing */\n"
    p_pert = compute_lud_structural_proxies(shogi_perturbed)
    rep_check = {
        "raw_bytes_changed": p_orig["raw_bytes"] != p_pert["raw_bytes"],
        "rule_token_count_invariant": p_orig["rule_token_count"] == p_pert["rule_token_count"],
        "rule_gzip_bytes_invariant": p_orig["rule_gzip_bytes"] == p_pert["rule_gzip_bytes"],
        "unique_ludeme_count_invariant": p_orig["unique_ludeme_count"] == p_pert["unique_ludeme_count"],
    }

    # 3. Exact small-board Gate 0C mirror equivalence & negative control
    g = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=False, east_bonus_x=None)
    g_r = MiniAsymBoardGame(width=3, height=3, max_plies=4, mirrored_setup=True, east_bonus_x=None)
    iso_clean = verify_mirror_equivalence(g, g_r)
    v_g = minimax_value(g)
    v_gr = minimax_value(g_r)

    # Proper mirror WITH mirrored board-frame rule (x=2 -> x=0)
    g_asym = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=False, east_bonus_x=2)
    g_asym_ok = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=True, east_bonus_x=0)
    iso_asym_ok = verify_mirror_equivalence(g_asym, g_asym_ok)

    # Intentional negative control: setup mirrored, but board-frame rule NOT mirrored (still x=2)
    g_asym_broken = MiniAsymBoardGame(width=3, height=3, max_plies=3, mirrored_setup=True, east_bonus_x=2)
    iso_asym_broken = verify_mirror_equivalence(g_asym, g_asym_broken)

    # 4. Synthetic motor-cost sensitivity grid (STRICTLY SYNTHETIC)
    # Show how sign of Delta_R = E[C_R(G^R) - C_R(G)] flips across (kappa_contra, alpha_aniso)!
    sens_rows = []
    p_grid = [0.5, 0.894, 0.90]  # 0.50 null, 0.894 Papadatou-Pastou et al. (2020)
    for kappa in [0.0, 0.15, 0.30]:
        for alpha in [0.0, 0.20, 0.40]:
            for theta_deg in [45.0, 135.0]:
                params = SyntheticMotorParams(
                    kappa_contra=kappa,
                    alpha_aniso=alpha,
                    theta_pref_r_deg=theta_deg,
                )
                res_r = paired_mirror_cost_delta(
                    g, g_r, params, n_episodes=300, seed=20261226, hand="R", south_only=False
                )
                res_l = paired_mirror_cost_delta(
                    g, g_r, params, n_episodes=300, seed=20261226, hand="L", south_only=False
                )
                for p_right in p_grid:
                    pop_delta = p_right * res_r["mean_delta"] + (1.0 - p_right) * res_l["mean_delta"]
                    sens_rows.append(
                        {
                            "data_origin": "SYNTHETIC_SENSITIVITY_ONLY",
                            "kappa_contra": kappa,
                            "alpha_aniso": alpha,
                            "theta_pref_r_deg": theta_deg,
                            "p_right_handed": p_right,
                            "delta_R_mean": round(res_r["mean_delta"], 4),
                            "delta_R_se": round(res_r["se_delta"], 4),
                            "delta_L_mean": round(res_l["mean_delta"], 4),
                            "delta_L_se": round(res_l["se_delta"], 4),
                            "pop_delta_mean": round(pop_delta, 4),
                            "favored_config_for_R": (
                                "TIE"
                                if abs(res_r["mean_delta"]) < 1e-6
                                else ("G_bishop_left" if res_r["mean_delta"] > 0 else "G_R_bishop_right")
                            ),
                        }
                    )

    out_sens = RES_DIR / "synthetic_mirror_sensitivity.csv"
    with out_sens.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    pilot_summary = {
        "representation_invariance_check": rep_check,
        "mirror_equivalence_clean_3x3_ply4": {**iso_clean, "minimax_G": v_g, "minimax_GR": v_gr},
        "mirror_equivalence_asym_rule_mirrored_ok": iso_asym_ok,
        "mirror_equivalence_negative_control_broken": iso_asym_broken,
        "synthetic_sensitivity_rows": len(sens_rows),
        "sign_flips_observed_for_R": sorted(set(r["favored_config_for_R"] for r in sens_rows)),
    }
    (RES_DIR / "pilot_verification_summary.json").write_text(
        json.dumps(pilot_summary, indent=2), encoding="utf-8"
    )

    # 5. Generate diagnostic figures directly from computed results
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1: H5 pilot separation — DLP .lud structural rule proxy vs literature log10(state space)
    bench_rows = [r for r in pilot_metric_rows if r["lit_state_space_log10"] != ""]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    colors = {"asymmetric_lr": "#d62728", "symmetric_lr": "#1f77b4", "empty_symmetric": "#2ca02c"}
    for r in bench_rows:
        x = float(r["rule_gzip_bytes"])
        y = float(r["lit_state_space_log10"])
        c = colors.get(str(r["setup_lr_symmetry"]), "#555555")
        ax.scatter(x, y, s=80, color=c, edgecolor="black", zorder=3)
        ax.annotate(
            r["pilot_game"],
            (x, y),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.set_xlabel("Normalized .lud Rule Description Gzip Length (bytes; structural proxy)")
    ax.set_ylabel("Literature State-Space Complexity, log10(|S|)")
    ax.set_title("Gate 0D Pilot (H5): Rule-Description Proxy vs. State-Space Complexity")
    ax.grid(True, linestyle="--", alpha=0.4)
    # Legend
    for lbl, col in [
        ("Asymmetric L/R setup", "#d62728"),
        ("Symmetric L/R setup", "#1f77b4"),
        ("Empty board start", "#2ca02c"),
    ]:
        ax.scatter([], [], color=col, edgecolor="black", label=lbl)
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pilot_cognitive_vs_computational.png")
    plt.close(fig)

    # Fig 2: Gate 0C Synthetic Motor-Cost Sensitivity (theta_pref_R = 45 deg, p = 0.894)
    sub = [r for r in sens_rows if r["theta_pref_r_deg"] == 45.0 and r["p_right_handed"] == 0.894]
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=200)
    for alpha in [0.0, 0.20, 0.40]:
        pts = sorted([r for r in sub if r["alpha_aniso"] == alpha], key=lambda d: d["kappa_contra"])
        xs = [r["kappa_contra"] for r in pts]
        ys = [r["pop_delta_mean"] for r in pts]
        ax.plot(xs, ys, marker="o", linewidth=2, label=f"Directional anisotropy alpha={alpha:.2f}")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Contralateral Grasp Penalty (kappa_contra; synthetic)")
    ax.set_ylabel("Population Delta = E[C(G^R) - C(G)] (synthetic cm-equiv)")
    ax.set_title("Gate 0C Synthetic Sensitivity (theta_pref_R=45 deg, p=0.894)\nPositive => G (Bishop-Left) lower cost; Negative => G^R lower cost")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_synthetic_mirror_sensitivity.png")
    plt.close(fig)

    print(json.dumps(pilot_summary, indent=2))
    print("\n--- Pilot metrics (H5 subset) ---")
    for r in pilot_metric_rows:
        print(
            f"{r['pilot_game']:18s} | sym={r['setup_lr_symmetry']:28s} | "
            f"tokens={r['rule_token_count']:4d} | gzip={r['rule_gzip_bytes']:4d} | "
            f"pieces={r['piece_type_defs']:2d} | log10S={str(r['lit_state_space_log10']):5s}"
        )


if __name__ == "__main__":
    main()
