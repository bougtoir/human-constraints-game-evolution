#!/usr/bin/env python3
"""Generate 3 publication-quality publication figures (300-dpi PNG, vector PDF, SVG)
strictly from authoritative canonical JSON/CSV outputs (zero hardcoded estimates)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
OUT_DIR = ROOT / "figures" / "entcom"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 9.8,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

STRATUM_SHORT = {
    "Mancala_Sowing_Family": "Mancala / Sowing",
    "War_Capture_Alquerque_Draughts": "Alquerque / Draughts",
    "Chess_Tafl_Chaturanga_Family": "Chess / Chaturanga / Tafl",
    "Space_Connection_Alignment_Territorial": "Space / Alignment / Territory",
    "Race_Tables_Family": "Race / Tables",
    "Hunt_Asymmetric_Family": "Hunt / Asymmetric",
    "Experimental_Modern_Reconstructed": "Experimental / Reconstructed",
    "Math_Nim_Puzzle_Family": "Math / Nim / Puzzle",
    "Line_Morris_Mill_Family": "Line / Morris / Mill",
    "Board_Other_Unclassified": "Other / Unclassified",
    "Blockade_Surround_Family": "Blockade / Surround",
    "Tafl_Family": "Tafl (separate)",
    "Pachisi_Cross_Circle_Family": "Cross & Circle",
}


def pretty_stratum(raw: str) -> str:
    if raw in STRATUM_SHORT:
        return STRATUM_SHORT[raw]
    return raw.replace("_Family", "").replace("_", " ")


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        kwargs = {"dpi": 300, "bbox_inches": "tight"} if ext == "png" else {"bbox_inches": "tight"}
        fig.savefig(OUT_DIR / f"{stem}.{ext}", **kwargs)
    plt.close(fig)


def main() -> None:
    df539 = pd.read_csv(RES_DIR / "gate2_rule_function_539.csv")
    fam_df = pd.read_csv(RES_DIR / "family_effects.csv")
    het = json.loads((RES_DIR / "gate1_5_family_heterogeneity_summary.json").read_text(encoding="utf-8"))
    g2 = json.loads((RES_DIR / "gate2_closure_summary.json").read_text(encoding="utf-8"))
    pb = json.loads((RES_DIR / "gate2_predictive_benchmark_summary.json").read_text(encoding="utf-8"))
    canon = json.loads((RES_DIR / "canonical_summary.json").read_text(encoding="utf-8"))
    panel = pd.read_csv(RES_DIR / "gate1_5_policy_panel_metrics.csv")
    panel_dlp = panel[panel["instance_id"].astype(str).str.startswith("DLP_GAME_")].copy()

    est = {(r["sample"], r["estimand"]): r for r in het["primary_estimands_table"]}
    cd = canon["cohort_and_episode_reconciliation"]
    n_valid_bf = len(df539)
    n_strata = len(fam_df)

    # ------------------------------------------------------------------
    # Figure 1: Corpus composition sensitivity & mechanism-group heterogeneity
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.1), gridspec_kw={"width_ratios": [1.05, 1.15]})

    manc = df539["lineage_family"] == "Mancala_Sowing_Family"
    n_manc = int(manc.sum())
    n_non_manc = int((~manc).sum())
    ax1.scatter(
        np.log10(df539.loc[~manc, "expanded_ast_nodes"]),
        np.log10(df539.loc[~manc, "bf_median"]),
        s=24, alpha=0.65, color="#1f4e79", edgecolors="none",
        label=f"Non-Mancala ({n_strata - 1} strata, n={n_non_manc})",
    )
    ax1.scatter(
        np.log10(df539.loc[manc, "expanded_ast_nodes"]),
        np.log10(df539.loc[manc, "bf_median"]),
        s=26, alpha=0.68, color="#c55a11", marker="^", edgecolors="none",
        label=f"Mancala / Sowing (n={n_manc})",
    )
    r_pool = est[("all_valid_bf", "pooled")]
    r_nm = est[("excluding_mancala", "pooled")]
    r_fe = est[("all_valid_bf", "board_plus_family_fe")]
    ax1.set_ylim(-0.72, 3.15)
    ax1.text(
        0.025, 0.03,
        f"Pooled (N={r_pool['n_games']}): ρ = {r_pool['estimate']:+.4f} "
        f"[{r_pool['family_cluster_boot_ci95_lo']:+.4f}, {r_pool['family_cluster_boot_ci95_hi']:+.4f}]\n"
        f"Excl. Mancala (N={r_nm['n_games']}): ρ = {r_nm['estimate']:+.4f} "
        f"[{r_nm['family_cluster_boot_ci95_lo']:+.4f}, {r_nm['family_cluster_boot_ci95_hi']:+.4f}]\n"
        f"Board + {n_strata}-stratum FE: ρ = {r_fe['estimate']:+.4f} "
        f"[{r_fe['family_cluster_boot_ci95_lo']:+.4f}, {r_fe['family_cluster_boot_ci95_hi']:+.4f}]",
        transform=ax1.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#f8f9fa", edgecolor="#cbd5e1", alpha=0.96),
    )
    ax1.set_xlabel("log10(Macro-expanded AST nodes)")
    ax1.set_ylabel("log10(Median legal branching factor, random policy)")
    ax1.set_title(f"A. Corpus Composition Sensitivity (N = {n_valid_bf})")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(alpha=0.22)

    fam_plot = fam_df.sort_values("partial_rho_ctrl_board", ascending=True).reset_index(drop=True)
    y_idx = np.arange(len(fam_plot))
    labels = [f"{pretty_stratum(r['source_backed_family'])} (n={int(r['n_valid_bf'])})" for _, r in fam_plot.iterrows()]
    colors = ["#c55a11" if "Mancala" in r["source_backed_family"] else "#1f4e79" for _, r in fam_plot.iterrows()]
    ax2.axvline(0.0, color="#334155", lw=0.9, ls="--")
    ax2.axvspan(
        r_fe["family_cluster_boot_ci95_lo"],
        r_fe["family_cluster_boot_ci95_hi"],
        color="#2563eb", alpha=0.12, label=f"Board+FE {n_strata}-cluster CI",
    )
    ax2.axvline(r_fe["estimate"], color="#2563eb", lw=1.2, ls="-", label=f"Board+FE ({r_fe['estimate']:+.3f})")
    xvals = fam_plot["partial_rho_ctrl_board"].to_numpy(dtype=float)
    xlo = np.maximum(0.0, xvals - fam_plot["partial_ci95_lo"].to_numpy(dtype=float))
    xhi = np.maximum(0.0, fam_plot["partial_ci95_hi"].to_numpy(dtype=float) - xvals)
    for yi, xv, lo, hi, col in zip(y_idx, xvals, xlo, xhi, colors):
        if np.isnan(xv):
            ax2.text(0.0, yi, "n too small for board-adj", ha="center", va="center", fontsize=7.6, color="#64748b", style="italic")
        else:
            ax2.errorbar(xv, yi, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, elinewidth=1.35, capsize=2.8, markersize=5.2)
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_ylim(-0.65, len(fam_plot) - 0.25)
    ax2.set_xlim(-1.05, 1.05)
    ax2.set_xlabel("Within-stratum board-adjusted rank correlation (95% game-level CI)")
    ax2.set_title(f"B. Mechanism-Group Heterogeneity ({n_strata} Non-Phylogenetic Strata)")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax2.grid(axis="x", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    save_all(fig, "Figure_1")

    # ------------------------------------------------------------------
    # Figure 2: UCT measurability profile & identical-40 policy comparison
    # ------------------------------------------------------------------
    s40 = g2["same40_policy_audit"]
    n_panel = len(panel_dlp)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1.0, 1.12]})

    panel_dlp = panel_dlp.merge(df539[["instance_id", "expanded_ast_nodes"]], on="instance_id", how="inner")
    uct_ok = panel_dlp["uct_bf_ep_balanced_mean"].notna()
    valid_p = panel_dlp[uct_ok]
    miss_p = panel_dlp[~uct_ok]
    n_uct_ok = len(valid_p)
    n_uct_miss = len(miss_p)

    ax1.scatter(
        np.log10(valid_p["expanded_ast_nodes"]),
        np.log10(valid_p["rand_bf_ep_balanced_mean"]),
        s=36, color="#1f4e79", alpha=0.84,
        label=f"UCT-valid (n={n_uct_ok}/{n_panel}; med AST={s40['missingness_profile']['valid_40_median_ast']:.1f})",
    )
    ax1.scatter(
        np.log10(miss_p["expanded_ast_nodes"]),
        np.log10(miss_p["rand_bf_ep_balanced_mean"]),
        s=44, color="#b91c1c", marker="x", lw=1.5,
        label=f"UCT-excluded (n={n_uct_miss}/{n_panel}; med AST={s40['missingness_profile']['excluded_32_median_ast']:.1f})",
    )
    ax1.set_xlabel("log10(Macro-expanded AST nodes)")
    ax1.set_ylabel("log10(Random episode-balanced legal branching)")
    ax1.set_ylim(-0.1, 3.05)
    ax1.set_title(f"A. Complexity-Dependent UCT Exclusion ({n_panel}-Game Panel)")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2)
    ax1.grid(alpha=0.22)

    cats = ["Pooled", "Board-Adj", "Board+FE", "Excl. Mancala"]
    r_vals = [
        s40["same40_random_ep_mean"]["pooled"],
        s40["same40_random_ep_mean"]["board_adj"],
        s40["same40_random_ep_mean"]["board_family_fe"],
        s40["same40_random_ep_mean"]["excl_mancala_pooled"],
    ]
    u_vals = [
        s40["same40_uct_ep_mean"]["pooled"],
        s40["same40_uct_ep_mean"]["board_adj"],
        s40["same40_uct_ep_mean"]["board_family_fe"],
        s40["same40_uct_ep_mean"]["excl_mancala_pooled"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax2.bar(x - w / 2, r_vals, width=w, color="#1f4e79", label=f"Random (identical n={s40['n_uct_valid']})")
    ax2.bar(x + w / 2, u_vals, width=w, color="#c55a11", label=f"UCT 64-iter (identical n={s40['n_uct_valid']})")
    ax2.axhline(0, color="#334155", lw=0.85)
    for xi, rv, uv in zip(x, r_vals, u_vals):
        ax2.text(xi - w / 2, rv + (-0.036 if rv < 0 else 0.028), f"{rv:+.2f}", ha="center", va="center", fontsize=8.0)
        ax2.text(xi + w / 2, uv + (-0.036 if uv < 0 else 0.028), f"{uv:+.2f}", ha="center", va="center", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylim(-0.76, 0.28)
    ax2.set_ylabel("Rank correlation (AST vs. episode-balanced BF)")
    ax2.set_title(f"B. Identical-{s40['n_uct_valid']} Random vs. UCT (Excl. Chess/Shogi/Xiangqi)")
    ax2.text(
        0.02, 0.03,
        f"UCT 4 accepted ep.: {s40['uct_four_accepted_episodes_completed_plus_censored_n']}/{s40['n_uct_valid']} "
        f"(uncensored: {s40['uct_four_fully_completed_without_censoring_n']}/{s40['n_uct_valid']})  |  "
        f"200-ply random censoring: {cd['pooled_episode_censor_rate']*100:.2f}%",
        transform=ax2.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8f9fa", edgecolor="#cbd5e1"),
    )
    ax2.legend(frameon=False, loc="upper left", fontsize=8.2)
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    save_all(fig, "Figure_2")

    # ------------------------------------------------------------------
    # Figure 3: Exploratory syntactic head proportions & grouped CV benchmarks
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1), gridspec_kw={"width_ratios": [0.95, 1.30]})

    e_ratio = g2["primary_539_estimands"]["exec_log_rest_gen_ratio"]["board_family_fe_partial"]
    unk_mean = g2["contextual_unknown_share_summary"]["mean"] * 100.0
    unk_gt20 = g2["contextual_unknown_share_summary"]["n_games_gt_20pct_unknown"]
    ax1.scatter(
        df539["exec_log_rest_gen_ratio"],
        np.log10(df539["bf_median"]),
        s=22, alpha=0.62, color="#1f4e79", edgecolors="none",
    )
    ax1.set_xlabel("Executable predicate-to-generator log ratio (Rubric v2)")
    ax1.set_ylabel("log10(Median legal branching factor)")
    ax1.set_ylim(-0.98, 3.12)
    ax1.set_title(f"A. Exploratory Syntactic Head Ratio vs. Branching (N = {n_valid_bf})")
    ax1.text(
        0.025, 0.03,
        f"Board + {n_strata}-stratum FE partial ρ = {e_ratio['point']:+.4f} "
        f"[{e_ratio['ci_low']:+.4f}, {e_ratio['ci_high']:+.4f}]\n"
        f"All-context unknown (ctx_unknown_share): {unk_mean:.2f}% (>20% in {unk_gt20})\n"
        "Exploratory syntax class (not human annotation / causal)",
        transform=ax1.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#cbd5e1"),
    )
    ax1.grid(alpha=0.22)

    ef = pb["exact_fingerprint_groupkfold_10"]
    off = pb["official_ludii_concepts_benchmark"]
    n_full = pb["n_games"]
    n_full_grp = pb["n_unique_exact_fp_clusters"]
    n_match = off["matched_n"]
    n_match_grp = off["unique_exact_fp_clusters_in_matched"]
    n_off_cols = len(off["official_concept_cols_used"])

    m_labels = [
        f"Full {n_full}\nBase",
        f"Full {n_full}\n+AST",
        f"Full {n_full}\n+Syntactic",
        f"Full {n_full}\n+AST+Syn",
        f"Match {n_match}\nBase",
        f"Match {n_match}\n+Off {n_off_cols}",
        f"Match {n_match}\n+Off+AST",
        f"Match {n_match}\n+Off+Syn",
        f"Match {n_match}\n+Off+Both",
    ]
    m_vals = [
        ef["board_family"],
        ef["board_family_plus_ast"],
        ef["board_family_plus_contextual_only"],
        ef["board_family_plus_ast_plus_contextual"],
        off["cv_r2_board_family"],
        off["cv_r2_base_plus_official"],
        off["cv_r2_base_plus_official_plus_ast"],
        off["cv_r2_base_plus_official_plus_ctx"],
        off["cv_r2_base_plus_official_plus_ast_and_ctx"],
    ]
    m_cols = ["#94a3b8", "#3b82f6", "#1d4ed8", "#1e3a8a", "#94a3b8", "#0f766e", "#0284c7", "#d97706", "#b91c1c"]
    xi = np.arange(len(m_labels))
    bars = ax2.bar(xi, m_vals, width=0.64, color=m_cols, alpha=0.88)
    ax2.axvline(3.5, color="#475569", ls=":", lw=1.1)
    for b, v in zip(bars, m_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0035, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(xi)
    ax2.set_xticklabels(m_labels, fontsize=7.8, rotation=24, ha="right")
    ax2.set_ylim(0.58, 0.745)
    ax2.set_ylabel("Out-of-sample Ridge R² (deterministic 10-fold Group CV)")
    ax2.set_title(
        f"B. Grouped CV: Full {n_full} ({n_full_grp} grp) vs. Official Concepts ({n_match}, {n_match_grp} grp)"
    )
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    save_all(fig, "Figure_3")
    print(f"Generated 3 publication figures (PNG 300dpi, PDF, SVG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
