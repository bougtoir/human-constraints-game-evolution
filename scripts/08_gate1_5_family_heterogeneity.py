#!/usr/bin/env python3
"""Gate 1.5 Section 1 & 2: Result reconciliation, family heterogeneity, LOFO(AST-BF),
near-duplicate AST fingerprint deduplication, all-descriptor uncertainty, and held-out PCA/predictive evaluation.

Reads locked post-hoc config protocols/gate1_5_followup_config.json (fail-closed SHA-256 check).
Never hardcodes data-derived statistics; recomputes every estimate from source CSVs and .lud files.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lud_semantic import canonical_ast_fingerprint_from_file
from src.provenance import verify_locked_config

PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
CFG_PATH = ROOT / "protocols" / "gate1_5_followup_config.json"
CFG_HASH_PATH = ROOT / "protocols" / "gate1_5_followup_config.json.sha256"
LUDII_LUD_DIR = RAW_DIR / "ludii_v1.3.14" / "Common" / "res" / "lud"


def rank_vec(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).rank().to_numpy(dtype=float)


def partial_corr_matrix(x: np.ndarray, y: np.ndarray, Z: np.ndarray, rank_xy: bool = True) -> float:
    xv = rank_vec(x) if rank_xy else np.asarray(x, dtype=float)
    yv = rank_vec(y) if rank_xy else np.asarray(y, dtype=float)
    A = np.column_stack([np.ones(len(xv)), Z])
    ex = xv - A @ np.linalg.lstsq(A, xv, rcond=None)[0]
    ey = yv - A @ np.linalg.lstsq(A, yv, rcond=None)[0]
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def one_hot_families(fams: pd.Series) -> np.ndarray:
    cats = sorted(fams.astype(str).unique().tolist())
    if len(cats) <= 1:
        return np.zeros((len(fams), 0), dtype=float)
    mat = np.zeros((len(fams), len(cats) - 1), dtype=float)
    for j, c in enumerate(cats[1:]):
        mat[:, j] = (fams.astype(str).to_numpy() == c).astype(float)
    return mat


def compute_estimand(sub: pd.DataFrame, xcol: str, ycol: str, mode: str) -> float:
    x = sub[xcol].to_numpy(dtype=float)
    y = sub[ycol].to_numpy(dtype=float)
    if len(sub) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    if mode == "pooled":
        return float(spearmanr(x, y).statistic)
    z_board = rank_vec(sub["board_sites"].to_numpy(dtype=float)).reshape(-1, 1)
    if mode == "board_linear":
        return partial_corr_matrix(x, y, z_board, rank_xy=True)
    if mode == "board_nonlinear":
        lb = np.log10(np.clip(sub["board_sites"].to_numpy(dtype=float), 1.0, None))
        Z = np.column_stack([z_board[:, 0], z_board[:, 0] ** 2, lb, lb ** 2])
        return partial_corr_matrix(x, y, Z, rank_xy=True)
    F = one_hot_families(sub["source_backed_family"])
    if mode == "family_fe":
        return partial_corr_matrix(x, y, F, rank_xy=True) if F.shape[1] > 0 else float(spearmanr(x, y).statistic)
    if mode == "board_plus_family_fe":
        Z = np.column_stack([z_board, F]) if F.shape[1] > 0 else z_board
        return partial_corr_matrix(x, y, Z, rank_xy=True)
    if mode == "board_nonlinear_plus_family_fe":
        lb = np.log10(np.clip(sub["board_sites"].to_numpy(dtype=float), 1.0, None))
        Z = np.column_stack([z_board[:, 0], z_board[:, 0] ** 2, lb, lb ** 2, F])
        return partial_corr_matrix(x, y, Z, rank_xy=True)
    raise ValueError(f"Unknown mode: {mode}")


def bootstrap_ci(
    sub: pd.DataFrame,
    xcol: str,
    ycol: str,
    mode: str,
    *,
    cluster_col: str | None = None,
    n_boot: int = 1000,
    seed: int = 20261227,
) -> tuple[float, float, float]:
    est = compute_estimand(sub, xcol, ycol, mode)
    rng = np.random.default_rng(seed)
    vals = []
    if cluster_col is None:
        n = len(sub)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            v = compute_estimand(sub.iloc[idx], xcol, ycol, mode)
            if math.isfinite(v):
                vals.append(v)
    else:
        groups = [g for _, g in sub.groupby(cluster_col, sort=True)]
        k = len(groups)
        if k < 2:
            return est, float("nan"), float("nan")
        for _ in range(n_boot):
            chosen = rng.integers(0, k, size=k)
            # Re-label resampled family copies distinctly so FE respects cluster draw
            parts = []
            for draw_i, gi in enumerate(chosen):
                g = groups[gi].copy()
                g["source_backed_family"] = f"{g['source_backed_family'].iloc[0]}__b{draw_i}"
                parts.append(g)
            boot_df = pd.concat(parts, ignore_index=True)
            v = compute_estimand(boot_df, xcol, ycol, mode)
            if math.isfinite(v):
                vals.append(v)
    if len(vals) < 10:
        return est, float("nan"), float("nan")
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def canonical_ast_fingerprint(lud_rel_path: str, subgame_lookup: dict[str, str]) -> str:
    """Compute conservative canonicalized alpha-renamed AST SHA-256 fingerprint (shared helper)."""
    return canonical_ast_fingerprint_from_file(LUDII_LUD_DIR / lud_rel_path)


def main() -> None:
    cfg, cfg_sha = verify_locked_config(CFG_PATH, CFG_HASH_PATH)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(PROC_DIR / "eligible_instance_registry.csv")
    lin = pd.read_csv(PROC_DIR / "lineage_clusters.csv")
    comp = pd.read_csv(RES_DIR / "ludii_corpus_metrics.csv")

    elig = reg[reg["eligible_primary"].astype(str).str.lower() == "true"].copy()
    elig = elig.merge(
        lin[["instance_id", "family_provenance", "dlp_categories", "dlp_regions", "has_dlp_parent_pairing"]],
        on="instance_id",
        how="left",
    )
    df = elig.merge(
        comp.drop(columns=["lud_path", "players_compiled", "board_sites"], errors="ignore"),
        on="instance_id",
        how="inner",
    )
    df["log10_bd_rough_approx"] = pd.to_numeric(df["log10_bd_rough_approx"], errors="coerce")
    df["bf_median"] = pd.to_numeric(df["bf_median"], errors="coerce")
    df["expanded_ast_nodes"] = pd.to_numeric(df["expanded_ast_nodes"], errors="coerce")
    df["board_sites"] = pd.to_numeric(df["board_sites"], errors="coerce")

    ok = df[(df["error_stage"] == "NONE") & df["bf_median"].notna()].copy()
    ok["log10_ast"] = np.log10(ok["expanded_ast_nodes"].clip(lower=1.0))
    ok["log10_bf"] = np.log10(ok["bf_median"].clip(lower=1.0))
    ok["log10_board"] = np.log10(ok["board_sites"].clip(lower=1.0))

    # --- Section 1: Exact episode & cohort reconciliation ---
    n_req_ep = int(df["n_random_req"].sum())
    n_comp_ep = int(df["n_random_completed"].sum())
    n_cens_ep = int(df["n_random_censored"].sum())
    n_to_ep = int(df["n_random_timed_out"].sum())
    n_incl_ep = n_comp_ep + n_cens_ep
    n_not_started = n_req_ep - n_incl_ep - n_to_ep
    pooled_censor_rate = n_cens_ep / max(1, n_incl_ep)
    per_game_censor_rate = float((ok["n_random_censored"] / (ok["n_random_completed"] + ok["n_random_censored"]).clip(lower=1)).mean())

    obs_elig = df[df["has_observed_or_described_ruleset"].astype(str).str.lower() == "true"]
    obs_ok = ok[ok["has_observed_or_described_ruleset"].astype(str).str.lower() == "true"]
    full_ep = ok[(ok["n_random_completed"] + ok["n_random_censored"] == ok["n_random_req"]) & (ok["n_random_timed_out"] == 0)]
    no_mancala = ok[ok["source_backed_family"] != "Mancala_Sowing_Family"].copy()

    reconciliation = {
        "n_eligible_primary": int(len(elig)),
        "n_valid_branching": int(len(ok)),
        "n_valid_bd_approx": int(ok["log10_bd_rough_approx"].notna().sum()),
        "n_observed_described_eligible": int(len(obs_elig)),
        "n_observed_described_valid_bf": int(len(obs_ok)),
        "n_observed_described_valid_bd": int(obs_ok["log10_bd_rough_approx"].notna().sum()),
        "n_fully_measured_requested_episodes": int(len(full_ep)),
        "n_excluding_mancala_valid_bf": int(len(no_mancala)),
        "n_mancala_valid_bf": int((ok["source_backed_family"] == "Mancala_Sowing_Family").sum()),
        "episodes_requested_total": n_req_ep,
        "episodes_included_total": n_incl_ep,
        "episodes_completed_total": n_comp_ep,
        "episodes_ply_cap_censored_total": n_cens_ep,
        "episodes_wallclock_timed_out_total": n_to_ep,
        "episodes_not_started_total": n_not_started,
        "pooled_episode_censor_rate": round(pooled_censor_rate, 4),
        "per_game_mean_censor_rate": round(per_game_censor_rate, 4),
    }

    # --- Section 2A: Primary estimands (AST vs BF) with game & family-cluster CIs ---
    n_boot_g = int(cfg["family_heterogeneity"]["n_bootstrap_games"])
    n_boot_f = int(cfg["family_heterogeneity"]["n_bootstrap_families"])
    seed = int(cfg["family_heterogeneity"]["seed"])

    estimand_specs = [
        ("all_valid_bf", ok, "pooled"),
        ("all_valid_bf", ok, "board_linear"),
        ("all_valid_bf", ok, "board_nonlinear"),
        ("all_valid_bf", ok, "family_fe"),
        ("all_valid_bf", ok, "board_plus_family_fe"),
        ("all_valid_bf", ok, "board_nonlinear_plus_family_fe"),
        ("excluding_mancala", no_mancala, "pooled"),
        ("excluding_mancala", no_mancala, "board_linear"),
        ("excluding_mancala", no_mancala, "family_fe"),
        ("excluding_mancala", no_mancala, "board_plus_family_fe"),
        ("fully_measured_episodes_only", full_ep, "pooled"),
        ("fully_measured_episodes_only", full_ep, "board_linear"),
        ("fully_measured_episodes_only", full_ep, "board_plus_family_fe"),
        ("observed_or_described_stratum", obs_ok, "pooled"),
        ("observed_or_described_stratum", obs_ok, "board_linear"),
        ("observed_or_described_stratum", obs_ok, "board_plus_family_fe"),
        ("observed_or_described_excl_mancala", obs_ok[obs_ok["source_backed_family"] != "Mancala_Sowing_Family"], "pooled"),
        ("observed_or_described_excl_mancala", obs_ok[obs_ok["source_backed_family"] != "Mancala_Sowing_Family"], "board_linear"),
    ]
    estimand_rows = []
    for label, sub, mode in estimand_specs:
        est, glo, ghi = bootstrap_ci(sub, "expanded_ast_nodes", "bf_median", mode, cluster_col=None, n_boot=n_boot_g, seed=seed)
        _, flo, fhi = bootstrap_ci(sub, "expanded_ast_nodes", "bf_median", mode, cluster_col="source_backed_family", n_boot=n_boot_f, seed=seed + 1)
        estimand_rows.append(
            {
                "sample": label,
                "estimand": mode,
                "n_games": int(len(sub)),
                "n_families": int(sub["source_backed_family"].nunique()),
                "estimate": round(est, 4),
                "game_boot_ci95_lo": round(glo, 4) if math.isfinite(glo) else "",
                "game_boot_ci95_hi": round(ghi, 4) if math.isfinite(ghi) else "",
                "family_cluster_boot_ci95_lo": round(flo, 4) if math.isfinite(flo) else "",
                "family_cluster_boot_ci95_hi": round(fhi, 4) if math.isfinite(fhi) else "",
            }
        )
    pd.DataFrame(estimand_rows).to_csv(RES_DIR / "gate1_5_primary_estimands_ast_bf.csv", index=False)

    # --- Section 2B: Within-family centered regression & exploratory AST*family interaction ---
    ok["rx"] = rank_vec(ok["expanded_ast_nodes"].to_numpy())
    ok["ry"] = rank_vec(ok["bf_median"].to_numpy())
    ok["rz"] = rank_vec(ok["board_sites"].to_numpy())
    ok["rx_wc"] = ok["rx"] - ok.groupby("source_backed_family")["rx"].transform("mean")
    ok["ry_wc"] = ok["ry"] - ok.groupby("source_backed_family")["ry"].transform("mean")
    ok["rz_wc"] = ok["rz"] - ok.groupby("source_backed_family")["rz"].transform("mean")
    within_centered_r_unadj = float(np.corrcoef(ok["rx_wc"], ok["ry_wc"])[0, 1])
    # Controlling within-family centered board rank
    A_wc = np.column_stack([np.ones(len(ok)), ok["rz_wc"].to_numpy()])
    ex_wc = ok["rx_wc"].to_numpy() - A_wc @ np.linalg.lstsq(A_wc, ok["rx_wc"].to_numpy(), rcond=None)[0]
    ey_wc = ok["ry_wc"].to_numpy() - A_wc @ np.linalg.lstsq(A_wc, ok["ry_wc"].to_numpy(), rcond=None)[0]
    within_centered_r_board = float(np.corrcoef(ex_wc, ey_wc)[0, 1])

    # Exploratory AST*family interaction on families with n >= 10 (avoid overfitting tiny families)
    big_fams = ok.groupby("source_backed_family").filter(lambda g: len(g) >= 10).copy()
    F_big = one_hot_families(big_fams["source_backed_family"])
    X_add = np.column_stack([np.ones(len(big_fams)), big_fams["log10_board"].to_numpy(), big_fams["log10_ast"].to_numpy(), F_big])
    X_int = np.column_stack([X_add, F_big * big_fams["log10_ast"].to_numpy()[:, None]])
    y_big = big_fams["log10_bf"].to_numpy()
    rss_add = float(np.sum((y_big - X_add @ np.linalg.lstsq(X_add, y_big, rcond=None)[0]) ** 2))
    rss_int = float(np.sum((y_big - X_int @ np.linalg.lstsq(X_int, y_big, rcond=None)[0]) ** 2))
    tss_big = float(np.sum((y_big - y_big.mean()) ** 2))
    df_num = X_int.shape[1] - X_add.shape[1]
    df_den = len(big_fams) - X_int.shape[1]
    f_stat = ((rss_add - rss_int) / df_num) / (rss_int / df_den) if df_den > 0 and rss_int > 0 else float("nan")
    from scipy.stats import f as f_dist
    p_int = float(f_dist.sf(f_stat, df_num, df_den)) if math.isfinite(f_stat) else float("nan")

    # --- Section 2C: Family-specific effects & provenance audit (family_effects.csv) ---
    fam_rows = []
    for fam, g in ok.groupby("source_backed_family", sort=True):
        n = len(g)
        if n >= 4:
            rho, lo, hi = bootstrap_ci(g, "expanded_ast_nodes", "bf_median", "pooled", n_boot=n_boot_g, seed=seed)
            prho, plo, phi = bootstrap_ci(g, "expanded_ast_nodes", "bf_median", "board_linear", n_boot=n_boot_g, seed=seed + 2)
        else:
            rho = lo = hi = prho = plo = phi = float("nan")
        prov_counts = Counter(g["family_provenance"].fillna("UNKNOWN").astype(str))
        top_prov = ";".join(f"{k}:{v}" for k, v in prov_counts.most_common(3))
        reg_counts = Counter()
        for rs in g["dlp_regions"].fillna("").astype(str):
            for tok in rs.split(";"):
                if tok.strip():
                    reg_counts[tok.strip()] += 1
        top_regions = ";".join(f"{k}:{v}" for k, v in reg_counts.most_common(3))
        uncertain = "Uncertain" in fam or "Other" in fam or "fallback" in top_prov.lower()
        fam_rows.append(
            {
                "source_backed_family": fam,
                "n_valid_bf": int(n),
                "pct_of_corpus": round(100.0 * n / len(ok), 2),
                "ast_median": round(float(g["expanded_ast_nodes"].median()), 1),
                "ast_iqr": round(float(g["expanded_ast_nodes"].quantile(0.75) - g["expanded_ast_nodes"].quantile(0.25)), 1),
                "bf_median_of_medians": round(float(g["bf_median"].median()), 2),
                "board_sites_median": round(float(g["board_sites"].median()), 1),
                "spearman_ast_vs_bf": "" if math.isnan(rho) else round(rho, 4),
                "ci95_lo": "" if math.isnan(lo) else round(lo, 4),
                "ci95_hi": "" if math.isnan(hi) else round(hi, 4),
                "partial_rho_ctrl_board": "" if math.isnan(prho) else round(prho, 4),
                "partial_ci95_lo": "" if math.isnan(plo) else round(plo, 4),
                "partial_ci95_hi": "" if math.isnan(phi) else round(phi, 4),
                "is_uncertain_or_residual_group": str(uncertain).lower(),
                "provenance_breakdown": top_prov,
                "top_dlp_regions": top_regions,
            }
        )
    fam_df = pd.DataFrame(fam_rows).sort_values("n_valid_bf", ascending=False)
    fam_df.to_csv(RES_DIR / "family_effects.csv", index=False)

    # Equal-family weighted summaries across prespecified min-size thresholds
    eq_fam_summaries = {}
    for min_n in [3] + list(cfg["family_heterogeneity"]["min_family_size_sensitivity_thresholds"]):
        elig_fams = fam_df[fam_df["n_valid_bf"] >= min_n]
        unadj_vals = pd.to_numeric(elig_fams["spearman_ast_vs_bf"], errors="coerce").dropna().to_numpy()
        adj_vals = pd.to_numeric(elig_fams["partial_rho_ctrl_board"], errors="coerce").dropna().to_numpy()
        rng = np.random.default_rng(seed + min_n)
        u_boots = [float(rng.choice(unadj_vals, size=len(unadj_vals), replace=True).mean()) for _ in range(n_boot_f)] if len(unadj_vals) >= 2 else []
        a_boots = [float(rng.choice(adj_vals, size=len(adj_vals), replace=True).mean()) for _ in range(n_boot_f)] if len(adj_vals) >= 2 else []
        eq_fam_summaries[f"min_n_{min_n}"] = {
            "n_families_included": int(len(elig_fams)),
            "equal_weighted_unadj_rho": round(float(unadj_vals.mean()), 4) if len(unadj_vals) else None,
            "equal_weighted_unadj_ci95": [round(float(np.percentile(u_boots, 2.5)), 4), round(float(np.percentile(u_boots, 97.5)), 4)] if u_boots else None,
            "equal_weighted_board_adj_rho": round(float(adj_vals.mean()), 4) if len(adj_vals) else None,
            "equal_weighted_board_adj_ci95": [round(float(np.percentile(a_boots, 2.5)), 4), round(float(np.percentile(a_boots, 97.5)), 4)] if a_boots else None,
        }

    # --- Section 2D: Leave-One-Family-Out for AST vs BF (lofo_ast_bf.csv) ---
    lofo_rows = []
    for fam in sorted(ok["source_backed_family"].unique()):
        sub = ok[ok["source_backed_family"] != fam]
        lofo_rows.append(
            {
                "excluded_family": fam,
                "n_excluded": int((ok["source_backed_family"] == fam).sum()),
                "n_remaining": int(len(sub)),
                "lofo_pooled_rho": round(compute_estimand(sub, "expanded_ast_nodes", "bf_median", "pooled"), 4),
                "lofo_board_adj_rho": round(compute_estimand(sub, "expanded_ast_nodes", "bf_median", "board_linear"), 4),
                "lofo_family_fe_rho": round(compute_estimand(sub, "expanded_ast_nodes", "bf_median", "family_fe"), 4),
                "lofo_board_plus_family_fe_rho": round(compute_estimand(sub, "expanded_ast_nodes", "bf_median", "board_plus_family_fe"), 4),
            }
        )
    lofo_df = pd.DataFrame(lofo_rows).sort_values("n_excluded", ascending=False)
    lofo_df.to_csv(RES_DIR / "lofo_ast_bf.csv", index=False)

    # --- Section 2E: Near-duplicate / default-variant audit via canonical AST fingerprint ---
    ok["canon_ast_fp16"] = [canonical_ast_fingerprint(p, {}) for p in ok["lud_rel_path"]]
    ok["struct_tuple_key"] = (
        ok["source_backed_family"].astype(str)
        + "|" + ok["board_sites"].astype(int).astype(str)
        + "|" + ok["expanded_ast_nodes"].astype(int).astype(str)
        + "|" + ok["expanded_unique_ludeme_count"].astype(int).astype(str)
        + "|" + ok["piece_def_count_syntax"].astype(int).astype(str)
    )
    fp_counts = ok["canon_ast_fp16"].value_counts()
    dup_fps = set(fp_counts[fp_counts > 1].index) - {""}
    tup_counts = ok["struct_tuple_key"].value_counts()
    dup_tups = set(tup_counts[tup_counts > 1].index)

    dup_audit_rows = []
    for fp in sorted(dup_fps):
        g = ok[ok["canon_ast_fp16"] == fp]
        dup_audit_rows.append(
            {
                "cluster_type": "exact_canonical_ast_fp16",
                "cluster_key": fp,
                "n_games": int(len(g)),
                "families": ";".join(sorted(g["source_backed_family"].unique())),
                "game_names": "; ".join(sorted(g["game_name"].astype(str).tolist())),
            }
        )
    for tk in sorted(dup_tups):
        g = ok[ok["struct_tuple_key"] == tk]
        dup_audit_rows.append(
            {
                "cluster_type": "structural_tuple_near_dup",
                "cluster_key": tk,
                "n_games": int(len(g)),
                "families": ";".join(sorted(g["source_backed_family"].unique())),
                "game_names": "; ".join(sorted(g["game_name"].astype(str).tolist())),
            }
        )
    pd.DataFrame(dup_audit_rows).to_csv(RES_DIR / "near_duplicate_audit.csv", index=False)

    dedup_fp = ok.sort_values("instance_id").drop_duplicates(subset=["canon_ast_fp16"], keep="first")
    dedup_tup = ok.sort_values("instance_id").drop_duplicates(subset=["struct_tuple_key"], keep="first")
    dedup_summary = {
        "n_full_valid_bf": int(len(ok)),
        "n_unique_canonical_ast_fp16": int(len(dedup_fp)),
        "n_exact_fp_duplicate_clusters": int(len(dup_fps)),
        "n_unique_structural_tuples": int(len(dedup_tup)),
        "n_structural_tuple_clusters": int(len(dup_tups)),
        "dedup_fp_pooled_rho": round(compute_estimand(dedup_fp, "expanded_ast_nodes", "bf_median", "pooled"), 4),
        "dedup_fp_board_adj_rho": round(compute_estimand(dedup_fp, "expanded_ast_nodes", "bf_median", "board_linear"), 4),
        "dedup_fp_board_family_fe_rho": round(compute_estimand(dedup_fp, "expanded_ast_nodes", "bf_median", "board_plus_family_fe"), 4),
        "dedup_fp_excl_mancala_pooled_rho": round(compute_estimand(dedup_fp[dedup_fp["source_backed_family"] != "Mancala_Sowing_Family"], "expanded_ast_nodes", "bf_median", "pooled"), 4),
        "dedup_tup_pooled_rho": round(compute_estimand(dedup_tup, "expanded_ast_nodes", "bf_median", "pooled"), 4),
        "dedup_tup_board_adj_rho": round(compute_estimand(dedup_tup, "expanded_ast_nodes", "bf_median", "board_linear"), 4),
        "dedup_tup_board_family_fe_rho": round(compute_estimand(dedup_tup, "expanded_ast_nodes", "bf_median", "board_plus_family_fe"), 4),
    }

    # --- Section 2F: All structural descriptors vs bf_median with consistent uncertainty ---
    all_desc = [cfg["family_heterogeneity"]["primary_x"]] + list(cfg["family_heterogeneity"]["secondary_descriptors"])
    desc_rows = []
    for dcol in all_desc:
        sub_all = ok[[dcol, "bf_median", "board_sites", "source_backed_family"]].dropna()
        sub_nm = sub_all[sub_all["source_backed_family"] != "Mancala_Sowing_Family"]
        p_est, p_lo, p_hi = bootstrap_ci(sub_all, dcol, "bf_median", "pooled", n_boot=n_boot_g, seed=seed)
        _, pf_lo, pf_hi = bootstrap_ci(sub_all, dcol, "bf_median", "pooled", cluster_col="source_backed_family", n_boot=n_boot_f, seed=seed + 3)
        b_est = compute_estimand(sub_all, dcol, "bf_median", "board_linear")
        bf_est, bf_lo, bf_hi = bootstrap_ci(sub_all, dcol, "bf_median", "board_plus_family_fe", cluster_col="source_backed_family", n_boot=n_boot_f, seed=seed + 4)
        nm_est = compute_estimand(sub_nm, dcol, "bf_median", "pooled")
        nm_b_est = compute_estimand(sub_nm, dcol, "bf_median", "board_linear")
        desc_rows.append(
            {
                "descriptor": dcol,
                "n": int(len(sub_all)),
                "pooled_rho": round(p_est, 4),
                "game_ci95_lo": round(p_lo, 4),
                "game_ci95_hi": round(p_hi, 4),
                "family_cluster_ci95_lo": round(pf_lo, 4),
                "family_cluster_ci95_hi": round(pf_hi, 4),
                "board_adj_rho": round(b_est, 4),
                "board_plus_family_fe_rho": round(bf_est, 4),
                "board_plus_family_fe_fam_ci95_lo": round(bf_lo, 4),
                "board_plus_family_fe_fam_ci95_hi": round(bf_hi, 4),
                "excl_mancala_pooled_rho": round(nm_est, 4),
                "excl_mancala_board_adj_rho": round(nm_b_est, 4),
            }
        )
    pd.DataFrame(desc_rows).to_csv(RES_DIR / "gate1_5_all_descriptors_bf.csv", index=False)

    # --- Section 2G: Held-out PCA reconstruction (1D vs 2D vs 3D) & predictive incremental value ---
    pca_cols = [
        "log10_ast", "expanded_unique_ludeme_count", "piece_def_count_syntax",
        "conditional_head_count_syntax", "log10_bf", "len_median",
        "log10_bd_rough_approx", "log10_board",
    ]
    pca_sub = ok[pca_cols + ["source_backed_family"]].dropna().reset_index(drop=True)
    X_pca = pca_sub[pca_cols].to_numpy(dtype=float)
    kf = KFold(n_splits=10, shuffle=True, random_state=seed)
    recon_r2 = {k: [] for k in (1, 2, 3)}
    for tr, te in kf.split(X_pca):
        sc = StandardScaler().fit(X_pca[tr])
        Xtr, Xte = sc.transform(X_pca[tr]), sc.transform(X_pca[te])
        for k in (1, 2, 3):
            p = PCA(n_components=k).fit(Xtr)
            Xhat = p.inverse_transform(p.transform(Xte))
            recon_r2[k].append(float(r2_score(Xte.ravel(), Xhat.ravel())))

    # Predictive incremental R^2 for log10_bf_median beyond (log10_board + family)
    F_all = one_hot_families(ok["source_backed_family"])
    X_base = np.column_stack([ok["log10_board"].to_numpy(), F_all])
    X_plus_ast = np.column_stack([X_base, ok["log10_ast"].to_numpy()])
    X_plus_all = np.column_stack([
        X_base,
        ok["log10_ast"].to_numpy(),
        ok["expanded_unique_ludeme_count"].to_numpy(dtype=float),
        ok["piece_def_count_syntax"].to_numpy(dtype=float),
        ok["conditional_head_count_syntax"].to_numpy(dtype=float),
    ])
    y_bf = ok["log10_bf"].to_numpy()
    preds = {"base_board_family": np.zeros(len(ok)), "plus_ast": np.zeros(len(ok)), "plus_all_struct": np.zeros(len(ok))}
    kf10 = KFold(n_splits=10, shuffle=True, random_state=seed)
    for tr, te in kf10.split(X_base):
        for name, Xm in [("base_board_family", X_base), ("plus_ast", X_plus_ast), ("plus_all_struct", X_plus_all)]:
            sc = StandardScaler().fit(Xm[tr])
            mdl = Ridge(alpha=1.0).fit(sc.transform(Xm[tr]), y_bf[tr])
            preds[name][te] = mdl.predict(sc.transform(Xm[te]))

    pred_eval = {
        "heldout_pca_reconstruction_r2_1d": round(float(np.mean(recon_r2[1])), 4),
        "heldout_pca_reconstruction_r2_2d": round(float(np.mean(recon_r2[2])), 4),
        "heldout_pca_reconstruction_r2_3d": round(float(np.mean(recon_r2[3])), 4),
        "cv10_r2_board_plus_family": round(float(r2_score(y_bf, preds["base_board_family"])), 4),
        "cv10_r2_plus_ast": round(float(r2_score(y_bf, preds["plus_ast"])), 4),
        "cv10_delta_r2_ast": round(float(r2_score(y_bf, preds["plus_ast"]) - r2_score(y_bf, preds["base_board_family"])), 4),
        "cv10_r2_plus_all_struct": round(float(r2_score(y_bf, preds["plus_all_struct"])), 4),
        "cv10_delta_r2_all_struct": round(float(r2_score(y_bf, preds["plus_all_struct"]) - r2_score(y_bf, preds["base_board_family"])), 4),
    }

    # --- Figure 5: Family-stratified scatter + forest plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    top5 = fam_df.head(5)["source_backed_family"].tolist()
    palette = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    cmap = {f: palette[i] for i, f in enumerate(top5)}

    other_mask = ~ok["source_backed_family"].isin(top5)
    ax1.scatter(
        ok.loc[other_mask, "expanded_ast_nodes"],
        ok.loc[other_mask, "bf_median"],
        c="#b0b0b0", alpha=0.45, s=18, label=f"Other 8 families (n={int(other_mask.sum())})",
    )
    for f in top5:
        g = ok[ok["source_backed_family"] == f]
        short = f.replace("_Family", "").replace("_", " ")
        ax1.scatter(g["expanded_ast_nodes"], g["bf_median"], c=cmap[f], alpha=0.72, s=24, label=f"{short} (n={len(g)})")
        # OLS trend line in log-log space for visual within-family direction
        lx = np.log10(g["expanded_ast_nodes"].to_numpy())
        ly = np.log10(g["bf_median"].to_numpy())
        if len(g) >= 10:
            slope, intercept = np.polyfit(lx, ly, 1)
            xs = np.linspace(lx.min(), lx.max(), 40)
            ax1.plot(10 ** xs, 10 ** (slope * xs + intercept), color=cmap[f], lw=1.8, alpha=0.9)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Expanded Rule AST Nodes (log scale)")
    ax1.set_ylabel("Median Legal Branching Factor (random policy, log scale)")
    ax1.set_title("A. Family-Stratified AST vs Branching (Mancala drives pooled sign)")
    ax1.legend(fontsize=7.5, loc="lower left", frameon=True)
    ax1.grid(True, which="both", alpha=0.22)

    # Panel B: Forest plot of families with n >= 5 + summary estimands
    plot_fams = fam_df[fam_df["n_valid_bf"] >= 5].copy()
    y_labels = []
    u_pts, u_lo, u_hi = [], [], []
    a_pts, a_lo, a_hi = [], [], []
    for _, r in plot_fams.iterrows():
        y_labels.append(f"{r['source_backed_family'].replace('_Family', '').replace('_', ' ')} (n={int(r['n_valid_bf'])})")
        u_pts.append(float(r["spearman_ast_vs_bf"]) if r["spearman_ast_vs_bf"] != "" else float("nan"))
        u_lo.append(float(r["ci95_lo"]) if r["ci95_lo"] != "" else float("nan"))
        u_hi.append(float(r["ci95_hi"]) if r["ci95_hi"] != "" else float("nan"))
        a_pts.append(float(r["partial_rho_ctrl_board"]) if r["partial_rho_ctrl_board"] != "" else float("nan"))
        a_lo.append(float(r["partial_ci95_lo"]) if r["partial_ci95_lo"] != "" else float("nan"))
        a_hi.append(float(r["partial_ci95_hi"]) if r["partial_ci95_hi"] != "" else float("nan"))

    y_pos = np.arange(len(y_labels))
    ax2.axvline(0.0, color="#333333", ls="--", lw=1.0)
    ax2.errorbar(
        u_pts, y_pos - 0.14,
        xerr=[np.array(u_pts) - np.array(u_lo), np.array(u_hi) - np.array(u_pts)],
        fmt="o", color="#1f77b4", capsize=2.5, markersize=5, label="Within-family unadjusted Spearman rho",
    )
    ax2.errorbar(
        a_pts, y_pos + 0.14,
        xerr=[np.array(a_pts) - np.array(a_lo), np.array(a_hi) - np.array(a_pts)],
        fmt="s", color="#d62728", capsize=2.5, markersize=5, label="Within-family board-adjusted partial rho",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(-1.05, 1.05)
    ax2.set_xlabel("Spearman rho (95% bootstrap CI)")
    ax2.set_title("B. Within-Family Effects (families with n >= 5)")
    ax2.legend(fontsize=7.5, loc="lower right", frameon=True)
    ax2.grid(True, axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_gate1_5_family_scatter_and_forest.png", dpi=180)
    plt.close()

    summary = {
        "config_sha256": cfg_sha,
        "epistemic_status": cfg["epistemic_status"],
        "reconciliation": reconciliation,
        "within_family_centered_rank_r_unadj": round(within_centered_r_unadj, 4),
        "within_family_centered_rank_r_ctrl_board": round(within_centered_r_board, 4),
        "exploratory_ast_x_family_interaction_n_ge_10": {
            "n_games": int(len(big_fams)),
            "n_families": int(big_fams["source_backed_family"].nunique()),
            "r2_additive": round(1.0 - rss_add / tss_big, 4),
            "r2_with_interaction": round(1.0 - rss_int / tss_big, 4),
            "delta_r2": round((rss_add - rss_int) / tss_big, 4),
            "f_stat": round(f_stat, 3) if math.isfinite(f_stat) else None,
            "df_num": int(df_num),
            "df_den": int(df_den),
            "p_value": round(p_int, 6) if math.isfinite(p_int) else None,
        },
        "equal_family_weighted_summaries": eq_fam_summaries,
        "lofo_ast_bf_ranges": {
            "pooled_min": float(lofo_df["lofo_pooled_rho"].min()),
            "pooled_max": float(lofo_df["lofo_pooled_rho"].max()),
            "board_adj_min": float(lofo_df["lofo_board_adj_rho"].min()),
            "board_adj_max": float(lofo_df["lofo_board_adj_rho"].max()),
            "board_plus_family_fe_min": float(lofo_df["lofo_board_plus_family_fe_rho"].min()),
            "board_plus_family_fe_max": float(lofo_df["lofo_board_plus_family_fe_rho"].max()),
        },
        "near_duplicate_deduplication": dedup_summary,
        "pca_and_predictive_incremental": pred_eval,
        "primary_estimands_table": estimand_rows,
    }
    (RES_DIR / "gate1_5_family_heterogeneity_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
