#!/usr/bin/env python3
"""Gate 1D: Frozen-protocol unified structural vs computational comparison via official Ludii v1.3.14.

Verifies frozen protocol SHA256 hash before running outcome analysis:
  1. Pilot 15-game UCT vs Random policy concordance batch.
  2. Full eligible primary corpus (N=545 DLP 2-player deterministic board games) bounded playouts.
  3. Pooled, within-board-size partial, family-balanced, leave-one-family-out, Observed/Described
     sensitivity stratum, and 2D-vs-1D PCA incremental information analyses.
  4. Generates figures/fig4_gate1d_structural_vs_computational.png.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import (
    build_cache_manifest,
    normalize_lud_rel_path,
    sha256_file,
    validate_cached_metrics,
    verify_locked_config,
)

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
PROTO_PATH = ROOT / "protocols" / "gate1_frozen_protocol.json"
PROTO_HASH_PATH = ROOT / "protocols" / "gate1_frozen_protocol.json.sha256"
JAVA_EVAL_PATH = ROOT / "java" / "LudiiBatchEvaluator.java"
LUDII_DIR = RAW_DIR / "ludii_v1.3.14"
LUDII_BUILD = RAW_DIR / "ludii_v1.3.14_build"
LUDII_LUD_DIR = LUDII_DIR / "Common" / "res" / "lud"


def build_ludii_classpath() -> str:
    jars = []
    for sub in ["Common/lib", "Core/lib", "AI/lib", "Features/lib", "Language/lib"]:
        d = LUDII_DIR / sub
        if d.exists():
            for j in sorted(d.glob("*.jar")):
                if "sources" not in j.name:
                    jars.append(str(j))
    parts = [
        str(LUDII_BUILD),
        str(LUDII_BUILD / "classes"),
        str(LUDII_DIR / "Common" / "res"),
        str(LUDII_DIR / "Core" / "res"),
        str(LUDII_DIR / "AI" / "res"),
        str(LUDII_DIR / "Features" / "res"),
    ] + jars
    return ":".join(parts)


def run_java_playout(
    manifest_tsv: Path,
    out_csv: Path,
    n_random: int,
    max_plies: int,
    seed: int,
    n_uct: int = 0,
    uct_secs: float = 0.02,
    per_game_ms: int = 1500,
) -> None:
    cp = build_ludii_classpath()
    cmd = [
        "java",
        "-Xmx2g",
        "-cp",
        cp,
        "LudiiBatchEvaluator",
        "--mode",
        "playout",
        "--manifest",
        str(manifest_tsv),
        "--out",
        str(out_csv),
        "--n-random",
        str(n_random),
        "--max-plies",
        str(max_plies),
        "--seed",
        str(seed),
        "--n-uct",
        str(n_uct),
        "--uct-secs",
        str(uct_secs),
        "--per-game-ms",
        str(per_game_ms),
    ]
    subprocess.run(cmd, check=True)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman rank correlation between x and y controlling for z."""
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    rz = pd.Series(z).rank().to_numpy(dtype=float)
    # Residualize rx and ry on rz via OLS
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 20261227) -> tuple[float, float, float]:
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = spearmanr(x[idx], y[idx]).statistic
        if math.isfinite(r):
            boots.append(float(r))
    return rho, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Fail-closed verification of frozen protocol hash (never auto-create missing hash)
    proto, actual_hash = verify_locked_config(PROTO_PATH, PROTO_HASH_PATH)

    reg_path = PROC_DIR / "eligible_instance_registry.csv"
    reg = pd.read_csv(reg_path)
    elig = reg[reg["eligible_primary"].astype(str).str.lower() == "true"].copy()
    assert len(elig) == proto["eligibility"]["primary_n_expected"], (
        f"Expected {proto['eligibility']['primary_n_expected']}, got {len(elig)}"
    )

    reg_sha = sha256_file(reg_path)
    java_sha = sha256_file(JAVA_EVAL_PATH)
    script_sha = sha256_file(Path(__file__))
    ludii_commit = proto["datasets"]["ludii_official_commit"]

    # 1. Pilot UCT vs Random concordance batch (13 DLP games + Hex = 14)
    pilot_names = [
        "Go", "Shogi", "Chess", "Xiangqi", "Makruk",
        "English Draughts", "Oware", "Nine Men's Morris", "Alquerque", "Hnefatafl",
        "Konane", "Fanorona", "Fox and Geese", "Shatranj", "Surakarta",
    ]
    pilot_df = elig[elig["game_name"].isin(pilot_names)].drop_duplicates(subset=["game_name"]).copy()
    pilot_ids = pilot_df["instance_id"].astype(str).tolist()
    pilot_csv = RES_DIR / "ludii_pilot_uct_vs_random.csv"
    pilot_manifest_path = RES_DIR / "ludii_pilot_uct_vs_random.manifest.json"
    pilot_cfg = proto["compute_budget"]["pilot_uct_vs_random"]
    expected_pilot_manifest = build_cache_manifest(
        protocol_sha256=actual_hash,
        registry_sha256=reg_sha,
        java_evaluator_sha256=java_sha,
        script_sha256=script_sha,
        ludii_commit=ludii_commit,
        expected_ids=pilot_ids,
        allowed_separators=["COMPARATOR_HEX_NON_DLP"],
        seed=pilot_cfg["seed"],
        extra={"batch": "pilot_uct_vs_random", "per_game_ms": int(pilot_cfg.get("per_game_ms", 10000))},
    )

    if "--force-playout" in sys.argv:
        pilot_tsv = RAW_DIR / "gate1d_pilot_manifest.tsv"
        with pilot_tsv.open("w", encoding="utf-8") as f:
            f.write("instance_id\tlud_path\n")
            for _, r in pilot_df.iterrows():
                f.write(f"{r['instance_id']}\t{LUDII_LUD_DIR / r['lud_rel_path']}\n")
            hex_p = LUDII_LUD_DIR / "board/space/connection/Hex.lud"
            if hex_p.exists():
                f.write(f"COMPARATOR_HEX_NON_DLP\t{hex_p}\n")
        print(f"Running pilot UCT vs Random batch ({len(pilot_df) + 1} games)...")
        run_java_playout(
            pilot_tsv, pilot_csv,
            n_random=pilot_cfg["n_random"],
            max_plies=pilot_cfg["max_plies"],
            seed=pilot_cfg["seed"],
            n_uct=pilot_cfg["n_uct"],
            uct_secs=pilot_cfg["uct_secs_per_move"],
            per_game_ms=int(pilot_cfg.get("per_game_ms", 10000)),
        )
        pdf = pd.read_csv(pilot_csv)
        if "lud_path" in pdf.columns:
            pdf["lud_path"] = pdf["lud_path"].map(normalize_lud_rel_path)
            pdf.to_csv(pilot_csv, index=False)
        written_pilot_manifest = dict(expected_pilot_manifest, csv_sha256=sha256_file(pilot_csv))
        pilot_manifest_path.write_text(json.dumps(written_pilot_manifest, indent=2) + "\n", encoding="utf-8")

    validate_cached_metrics(
        pilot_csv,
        pilot_manifest_path,
        expected_pilot_manifest,
        expected_ids=pilot_ids,
        allowed_separators=["COMPARATOR_HEX_NON_DLP"],
    )

    # 2. Main eligible corpus batch (N=540) split across 2 parallel Java workers
    corpus_csv = RES_DIR / "ludii_corpus_metrics.csv"
    corpus_manifest_path = RES_DIR / "ludii_corpus_metrics.manifest.json"
    corpus_cfg = proto["compute_budget"]["main_corpus_batch"]
    elig_ids = elig["instance_id"].astype(str).tolist()
    expected_corpus_manifest = build_cache_manifest(
        protocol_sha256=actual_hash,
        registry_sha256=reg_sha,
        java_evaluator_sha256=java_sha,
        script_sha256=script_sha,
        ludii_commit=ludii_commit,
        expected_ids=elig_ids,
        allowed_separators=[],
        seed=corpus_cfg["seed"],
        extra={"batch": "main_corpus_batch", "per_game_ms": int(corpus_cfg.get("per_game_ms", 4000))},
    )

    if "--force-playout" in sys.argv:
        n_workers = corpus_cfg["parallel_workers"]
        rows = list(elig.itertuples(index=False))
        chunks = [rows[i::n_workers] for i in range(n_workers)]
        chunk_csvs = []
        tasks = []
        for wi, ch in enumerate(chunks):
            tsv = RAW_DIR / f"gate1d_corpus_chunk{wi}.tsv"
            ocsv = RAW_DIR / f"gate1d_corpus_chunk{wi}.csv"
            chunk_csvs.append(ocsv)
            with tsv.open("w", encoding="utf-8") as f:
                f.write("instance_id\tlud_path\n")
                for r in ch:
                    f.write(f"{r.instance_id}\t{LUDII_LUD_DIR / r.lud_rel_path}\n")
            tasks.append((tsv, ocsv, corpus_cfg["n_random"], corpus_cfg["max_plies"], corpus_cfg["seed"] + wi * 997, 0, 0.02, int(corpus_cfg.get("per_game_ms", 4000))))

        print(f"Running main Ludii v1.3.14 corpus batch (N={len(rows)} games across {n_workers} workers)...")
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(run_java_playout, *t) for t in tasks]
            for fut in futs:
                fut.result()

        dfs = [pd.read_csv(c) for c in chunk_csvs]
        full_df = pd.concat(dfs, ignore_index=True)
        if "lud_path" in full_df.columns:
            full_df["lud_path"] = full_df["lud_path"].map(normalize_lud_rel_path)
        full_df.to_csv(corpus_csv, index=False)
        written_corpus_manifest = dict(expected_corpus_manifest, csv_sha256=sha256_file(corpus_csv))
        corpus_manifest_path.write_text(json.dumps(written_corpus_manifest, indent=2) + "\n", encoding="utf-8")

    # 3. Unified comparative statistical analysis (fail-closed cache validation)
    comp = validate_cached_metrics(
        corpus_csv,
        corpus_manifest_path,
        expected_corpus_manifest,
        expected_ids=elig_ids,
        allowed_separators=[],
    )
    df = elig.merge(
        comp.drop(columns=["lud_path", "players_compiled", "board_sites"], errors="ignore"),
        on="instance_id",
        how="inner",
    )
    ok = df[(df["error_stage"] == "NONE") & df["bf_median"].notna()].copy()
    ok["log10_ast_nodes"] = np.log10(ok["expanded_ast_nodes"].astype(float).clip(lower=1.0))
    ok["log10_bf_median"] = np.log10(ok["bf_median"].astype(float).clip(lower=1.0))
    ok["log10_board_sites"] = np.log10(ok["board_sites"].astype(float).clip(lower=1.0))
    ok["log10_bd_rough_approx"] = pd.to_numeric(ok["log10_bd_rough_approx"], errors="coerce")

    # Primary bivariate + partial Spearman correlations (pooled)
    pairs = [
        ("expanded_ast_nodes", "bf_median"),
        ("expanded_ast_nodes", "bf_p90"),
        ("expanded_ast_nodes", "len_median"),
        ("expanded_ast_nodes", "log10_bd_rough_approx"),
        ("expanded_unique_ludeme_count", "bf_median"),
        ("expanded_unique_ludeme_count", "log10_bd_rough_approx"),
        ("piece_def_count_syntax", "bf_median"),
        ("piece_def_count_syntax", "log10_bd_rough_approx"),
        ("conditional_head_count_syntax", "bf_median"),
        ("expanded_gzip_bytes_impl_dependent", "log10_bd_rough_approx"),
        ("board_sites", "bf_median"),
        ("board_sites", "log10_bd_rough_approx"),
    ]
    corr_summary = []
    for xcol, ycol in pairs:
        cols = list(dict.fromkeys([xcol, ycol, "board_sites"]))
        sub = ok[cols].dropna()
        x = sub[xcol].to_numpy(dtype=float)
        y = sub[ycol].to_numpy(dtype=float)
        z = sub["board_sites"].to_numpy(dtype=float)
        rho, lo, hi = bootstrap_spearman_ci(x, y)
        prho = partial_spearman(x, y, z) if xcol != "board_sites" else float("nan")
        corr_summary.append(
            {
                "x_descriptor": xcol,
                "y_descriptor": ycol,
                "n": int(len(sub)),
                "pooled_spearman_rho": round(rho, 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
                "partial_rho_ctrl_board_sites": "" if math.isnan(prho) else round(prho, 4),
            }
        )
    pd.DataFrame(corr_summary).to_csv(RES_DIR / "gate1d_correlations.csv", index=False)

    # Family-stratified, family-balanced, and leave-one-family-out for primary pair (expanded_ast_nodes vs log10_bd_rough_approx & bf_median)
    fam_rows = []
    for fam, grp in ok.groupby("source_backed_family"):
        sub = grp[["expanded_ast_nodes", "bf_median", "log10_bd_rough_approx", "board_sites"]].dropna()
        n_f = len(sub)
        r_bf = float(spearmanr(sub["expanded_ast_nodes"], sub["bf_median"]).statistic) if n_f >= 5 else float("nan")
        r_bd = float(spearmanr(sub["expanded_ast_nodes"], sub["log10_bd_rough_approx"]).statistic) if n_f >= 5 else float("nan")
        fam_rows.append(
            {
                "source_backed_family": fam,
                "n_games": int(n_f),
                "median_ast_nodes": round(float(sub["expanded_ast_nodes"].median()), 1) if n_f else "",
                "median_bf_median": round(float(sub["bf_median"].median()), 2) if n_f else "",
                "median_log10_bd_rough": round(float(sub["log10_bd_rough_approx"].median()), 2) if n_f else "",
                "within_family_rho_ast_vs_bf": "" if math.isnan(r_bf) else round(r_bf, 4),
                "within_family_rho_ast_vs_bd": "" if math.isnan(r_bd) else round(r_bd, 4),
            }
        )
    fam_df = pd.DataFrame(fam_rows).sort_values("n_games", ascending=False)
    fam_df.to_csv(RES_DIR / "gate1d_family_stratified.csv", index=False)

    valid_fams = [r["within_family_rho_ast_vs_bd"] for r in fam_rows if r["within_family_rho_ast_vs_bd"] != ""]
    fam_balanced_rho_bd = float(np.mean(valid_fams)) if valid_fams else float("nan")

    # Leave-one-family-out range for primary pair (expanded_ast_nodes vs log10_bd_rough_approx)
    lofo_rhos = {}
    sub_all = ok[["expanded_ast_nodes", "log10_bd_rough_approx", "source_backed_family"]].dropna()
    for fam in sorted(sub_all["source_backed_family"].unique()):
        sub_l = sub_all[sub_all["source_backed_family"] != fam]
        lofo_rhos[fam] = round(float(spearmanr(sub_l["expanded_ast_nodes"], sub_l["log10_bd_rough_approx"]).statistic), 4)

    # Observed/Described sensitivity stratum (n<=525)
    obs_ok = ok[ok["has_observed_or_described_ruleset"].astype(str).str.lower() == "true"]
    sub_obs = obs_ok[["expanded_ast_nodes", "log10_bd_rough_approx", "bf_median", "board_sites"]].dropna()
    obs_rho_bd = float(spearmanr(sub_obs["expanded_ast_nodes"], sub_obs["log10_bd_rough_approx"]).statistic)
    obs_prho_bd = partial_spearman(
        sub_obs["expanded_ast_nodes"].to_numpy(float),
        sub_obs["log10_bd_rough_approx"].to_numpy(float),
        sub_obs["board_sites"].to_numpy(float),
    )

    # 2D vs 1D PCA on standardized [structural + computational] descriptors
    pca_cols = [
        "log10_ast_nodes",
        "expanded_unique_ludeme_count",
        "piece_def_count_syntax",
        "conditional_head_count_syntax",
        "log10_bf_median",
        "len_median",
        "log10_bd_rough_approx",
        "log10_board_sites",
    ]
    X_pca = ok[pca_cols].dropna().to_numpy(dtype=float)
    Xz = (X_pca - X_pca.mean(axis=0)) / X_pca.std(axis=0)
    _, svals, vt = np.linalg.svd(Xz, full_matrices=False)
    evr = (svals ** 2) / np.sum(svals ** 2)

    # Pilot UCT vs Random rank concordance
    pil = pd.read_csv(pilot_csv)
    pil_bf = pil[pil["uct_bf_mean"].notna() & pil["bf_mean"].notna()]
    pil_len = pil[pil["uct_len_mean"].notna() & pil["len_mean"].notna()]
    uct_bf_rho = float(spearmanr(pil_bf["bf_mean"], pil_bf["uct_bf_mean"]).statistic) if len(pil_bf) >= 5 else float("nan")
    uct_len_rho = float(spearmanr(pil_len["len_mean"], pil_len["uct_len_mean"]).statistic) if len(pil_len) >= 5 else float("nan")

    summary = {
        "protocol_sha256": actual_hash,
        "n_eligible_primary": int(len(elig)),
        "n_playout_ok": int(len(ok)),
        "n_playout_failed": int(len(elig) - len(ok)),
        "n_games_valid_length_stats": int(ok["len_median"].notna().sum()),
        "n_games_with_wallclock_timeout": int((ok["n_random_timed_out"].fillna(0) > 0).sum()) if "n_random_timed_out" in ok.columns else 0,
        "n_games_budget_exhausted": int(ok["budget_exhausted"].astype(str).str.lower().eq("true").sum()) if "budget_exhausted" in ok.columns else 0,
        "mean_random_censor_rate": round(float(ok["random_censor_rate"].dropna().mean()), 4),
        "pct_games_with_any_censoring": round(100.0 * float((ok["random_censor_rate"].dropna() > 0).mean()), 2),
        "pooled_ast_vs_bf_median": next(r for r in corr_summary if r["x_descriptor"] == "expanded_ast_nodes" and r["y_descriptor"] == "bf_median"),
        "pooled_ast_vs_log10_bd": next(r for r in corr_summary if r["x_descriptor"] == "expanded_ast_nodes" and r["y_descriptor"] == "log10_bd_rough_approx"),
        "family_balanced_mean_rho_ast_vs_bd": round(fam_balanced_rho_bd, 4),
        "leave_one_family_out_rho_min": min(lofo_rhos.values()),
        "leave_one_family_out_rho_max": max(lofo_rhos.values()),
        "observed_described_stratum_n": int(len(sub_obs)),
        "observed_described_rho_ast_vs_bd": round(obs_rho_bd, 4),
        "observed_described_partial_rho_ctrl_board_sites": round(obs_prho_bd, 4),
        "pca_variance_explained_pc1_pc2_pc3": [round(float(x), 4) for x in evr[:3]],
        "pca_cumulative_2d": round(float(evr[0] + evr[1]), 4),
        "pca_pc1_loadings": {c: round(float(v), 3) for c, v in zip(pca_cols, vt[0])},
        "pca_pc2_loadings": {c: round(float(v), 3) for c, v in zip(pca_cols, vt[1])},
        "pilot_uct_vs_random_n": int(len(pil_bf)),
        "pilot_uct_vs_random_len_n": int(len(pil_len)),
        "pilot_uct_vs_random_bf_spearman": round(uct_bf_rho, 4),
        "pilot_uct_vs_random_len_spearman": None if math.isnan(uct_len_rho) else round(uct_len_rho, 4),
    }
    (RES_DIR / "gate1d_comparative_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Figure 4: Unified DLP Corpus Structural Complexity vs Ludii v1.3.14 Search Burden (N=545)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)
    top_fams = fam_df.head(6)["source_backed_family"].tolist()
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    fam_color = {f: palette[i] for i, f in enumerate(top_fams)}

    for fam, grp in ok.groupby("source_backed_family"):
        c = fam_color.get(fam, "#bbbbbb")
        lbl = fam.replace("_Family", "").replace("_", " ") if fam in fam_color else None
        alpha = 0.72 if fam in fam_color else 0.45
        axes[0].scatter(grp["log10_ast_nodes"], grp["log10_bd_rough_approx"], c=c, alpha=alpha, s=24, label=lbl)
        axes[1].scatter(grp["log10_ast_nodes"], grp["log10_bf_median"], c=c, alpha=alpha, s=24, label=lbl)

    # Annotate key well-known games
    for gname in ["Go", "Shogi", "Chess", "Xiangqi", "Oware", "Nine Men's Morris", "English Draughts"]:
        sub_g = ok[ok["game_name"] == gname]
        if len(sub_g) > 0:
            row = sub_g.iloc[0]
            axes[0].annotate(gname, (row["log10_ast_nodes"], row["log10_bd_rough_approx"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points", fontweight="bold")
            axes[1].annotate(gname, (row["log10_ast_nodes"], row["log10_bf_median"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points", fontweight="bold")

    r_bd = summary["pooled_ast_vs_log10_bd"]
    r_bf = summary["pooled_ast_vs_bf_median"]
    axes[0].set_xlabel("log10(Expanded Semantic Rule AST Nodes)")
    axes[0].set_ylabel("log10(B^D) Rough Policy-Dependent Approx (Random, <=200 plies)")
    axes[0].set_title(f"Structural Rule Size vs Rough Search Burden (N={len(ok)} DLP games)\nSpearman rho={r_bd['pooled_spearman_rho']} (partial|board={r_bd['partial_rho_ctrl_board_sites']})")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right", framealpha=0.85)

    axes[1].set_xlabel("log10(Expanded Semantic Rule AST Nodes)")
    axes[1].set_ylabel("log10(Median Branching Factor, Ludii v1.3.14)")
    axes[1].set_title(f"Structural Rule Size vs Median Branching Factor (N={len(ok)})\nSpearman rho={r_bf['pooled_spearman_rho']} (partial|board={r_bf['partial_rho_ctrl_board_sites']})")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_gate1d_structural_vs_computational.png")
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
