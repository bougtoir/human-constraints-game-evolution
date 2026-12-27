#!/usr/bin/env python3
"""Gate 1.5 Section 4: Preselected 72-game family-balanced policy & censoring sensitivity panel.

Selects a family-balanced panel of 72 DLP games (+ separate Hex comparator) using a fixed seed
purely by family stratification (outcome-blind, never filtered by observed sign).
Runs 10 random + 4 fixed-iteration UCT (64 iterations/move) episodes per game via
LudiiPolicyPanelEvaluator, validates provenance fail-closed, and compares:
  - Move-weighted median BF vs episode-balanced BF vs initial-state BF vs phase-stratified BF
  - Target correlations (AST vs BF: pooled, board-adjusted, board+family-FE, excl-Mancala)
    across BOTH Random and UCT policies (not just rank concordance!)
  - Per-episode completion / 200-ply censoring / timeout / not-started counts and RMST(200)
"""
from __future__ import annotations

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
    sha256_file,
    validate_cached_metrics,
    verify_locked_config,
)

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
CFG_PATH = ROOT / "protocols" / "gate1_5_followup_config.json"
CFG_HASH_PATH = ROOT / "protocols" / "gate1_5_followup_config.json.sha256"
JAVA_SRC = ROOT / "java" / "LudiiPolicyPanelEvaluator.java"
LUDII_DIR = RAW_DIR / "ludii_v1.3.14"
LUDII_BUILD = RAW_DIR / "ludii_v1.3.14_build"
LUDII_LUD_DIR = LUDII_DIR / "Common" / "res" / "lud"


def build_cp() -> str:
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


def select_family_balanced_panel(elig: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
    """Outcome-blind family-stratified panel selection with small-family inclusion."""
    rng = np.random.default_rng(seed)
    fams = sorted(elig["source_backed_family"].unique().tolist())
    # Allocate at least min(n_f, 2) per small family, then proportional up to target_n
    counts = {f: int((elig["source_backed_family"] == f).sum()) for f in fams}
    alloc = {f: min(counts[f], 2) for f in fams}
    rem = target_n - sum(alloc.values())
    big_fams = [f for f in fams if counts[f] > alloc[f]]
    while rem > 0 and big_fams:
        tot_avail = sum(counts[f] - alloc[f] for f in big_fams)
        added = 0
        for f in big_fams:
            if rem <= 0:
                break
            cap = counts[f] - alloc[f]
            if cap <= 0:
                continue
            share = max(1, int(round(rem * cap / max(1, tot_avail))))
            take = min(cap, share, rem)
            alloc[f] += take
            rem -= take
            added += take
        if added == 0:
            break
        big_fams = [f for f in fams if counts[f] > alloc[f]]

    parts = []
    for f in fams:
        g = elig[elig["source_backed_family"] == f].sort_values("instance_id").reset_index(drop=True)
        k = alloc[f]
        idx = sorted(rng.choice(len(g), size=k, replace=False).tolist())
        parts.append(g.iloc[idx])
    return pd.concat(parts, ignore_index=True).sort_values("instance_id").reset_index(drop=True)


def partial_spearman(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    A = np.column_stack([np.ones(len(rx)), Z])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def one_hot_fam(s: pd.Series) -> np.ndarray:
    cats = sorted(s.astype(str).unique().tolist())
    if len(cats) <= 1:
        return np.zeros((len(s), 0))
    m = np.zeros((len(s), len(cats) - 1))
    for j, c in enumerate(cats[1:]):
        m[:, j] = (s.astype(str).to_numpy() == c).astype(float)
    return m


def target_corrs(sub: pd.DataFrame, ycol: str) -> dict:
    s = sub[["expanded_ast_nodes", ycol, "board_sites", "source_backed_family"]].dropna()
    if len(s) < 6:
        return {"n": int(len(s)), "pooled_rho": None, "board_adj_rho": None, "board_family_fe_rho": None, "excl_mancala_pooled_rho": None}
    x = s["expanded_ast_nodes"].to_numpy(dtype=float)
    y = s[ycol].to_numpy(dtype=float)
    zb = pd.Series(s["board_sites"].to_numpy(dtype=float)).rank().to_numpy().reshape(-1, 1)
    F = one_hot_fam(s["source_backed_family"])
    nm = s[s["source_backed_family"] != "Mancala_Sowing_Family"]
    return {
        "n": int(len(s)),
        "pooled_rho": round(float(spearmanr(x, y).statistic), 4),
        "board_adj_rho": round(partial_spearman(x, y, zb), 4),
        "board_family_fe_rho": round(partial_spearman(x, y, np.column_stack([zb, F]) if F.shape[1] else zb), 4),
        "excl_mancala_pooled_rho": round(float(spearmanr(nm["expanded_ast_nodes"], nm[ycol]).statistic), 4) if len(nm) >= 4 else None,
    }


def main() -> None:
    cfg, cfg_sha = verify_locked_config(CFG_PATH, CFG_HASH_PATH)
    pcfg = cfg["policy_and_censoring_panel"]
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    reg_path = PROC_DIR / "eligible_instance_registry.csv"
    reg = pd.read_csv(reg_path)
    elig = reg[reg["eligible_primary"].astype(str).str.lower() == "true"].copy()
    panel = select_family_balanced_panel(elig, int(pcfg["target_panel_size"]), int(pcfg["base_seed"]))
    panel_ids = panel["instance_id"].astype(str).tolist()

    metrics_csv = RES_DIR / "gate1_5_policy_panel_metrics.csv"
    ep_csv = RES_DIR / "gate1_5_policy_panel_episodes.csv"
    manifest_json = RES_DIR / "gate1_5_policy_panel_metrics.manifest.json"

    expected_manifest = build_cache_manifest(
        protocol_sha256=cfg_sha,
        registry_sha256=sha256_file(reg_path),
        java_evaluator_sha256=sha256_file(JAVA_SRC),
        script_sha256=sha256_file(Path(__file__)),
        ludii_commit=cfg["pinned_sources"]["ludii_commit"],
        expected_ids=panel_ids,
        allowed_separators=["COMPARATOR_HEX_NON_DLP"],
        seed=int(pcfg["base_seed"]),
        extra={"uct_iterations_per_move": int(pcfg["uct_iterations_per_move"]), "panel_size": len(panel_ids)},
    )

    if "--force-playout" in sys.argv or not metrics_csv.exists():
        cp = build_cp()
        subprocess.run(["javac", "-encoding", "UTF-8", "-cp", cp, "-d", str(LUDII_BUILD), str(JAVA_SRC)], check=True)
        # Split across 2 parallel workers (per-episode seed is SHA-256 of instance_id|policy|ep|seed -> worker-order invariant!)
        rows = list(panel.itertuples(index=False))
        hex_p = LUDII_LUD_DIR / "board/space/connection/Hex.lud"
        all_entries = [(r.instance_id, str(LUDII_LUD_DIR / r.lud_rel_path)) for r in rows]
        if hex_p.exists():
            all_entries.append(("COMPARATOR_HEX_NON_DLP", str(hex_p)))

        chunks = [all_entries[i::2] for i in range(2)]
        out_m, out_e = [], []

        def run_chunk(wi: int, ch: list[tuple[str, str]]) -> None:
            tsv = RAW_DIR / f"gate1_5_panel_chunk{wi}.tsv"
            mc = RAW_DIR / f"gate1_5_panel_metrics_chunk{wi}.csv"
            ec = RAW_DIR / f"gate1_5_panel_episodes_chunk{wi}.csv"
            with tsv.open("w", encoding="utf-8") as f:
                f.write("instance_id\tlud_path\n")
                for iid, lp in ch:
                    f.write(f"{iid}\t{lp}\n")
            cmd = [
                "java", "-Xmx2g", "-cp", cp, "LudiiPolicyPanelEvaluator",
                "--manifest", str(tsv),
                "--out", str(mc),
                "--episode-log", str(ec),
                "--n-random", str(pcfg["n_random_episodes"]),
                "--n-uct", str(pcfg["n_uct_episodes"]),
                "--uct-iters", str(pcfg["uct_iterations_per_move"]),
                "--max-plies", str(pcfg["max_plies"]),
                "--per-game-random-ms", str(pcfg["per_game_random_ms"]),
                "--per-game-uct-ms", str(pcfg["per_game_uct_ms"]),
                "--seed", str(pcfg["base_seed"]),
            ]
            subprocess.run(cmd, check=True)

        print(f"Running 72-game (+Hex) fixed-iteration UCT vs Random panel across 2 workers...")
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(run_chunk, wi, ch) for wi, ch in enumerate(chunks)]
            for fut in futs:
                fut.result()

        m_df = pd.concat([pd.read_csv(RAW_DIR / f"gate1_5_panel_metrics_chunk{wi}.csv") for wi in range(2)], ignore_index=True)
        e_df = pd.concat([pd.read_csv(RAW_DIR / f"gate1_5_panel_episodes_chunk{wi}.csv") for wi in range(2)], ignore_index=True)
        m_df = m_df.sort_values("instance_id").reset_index(drop=True)
        e_df = e_df.sort_values(["instance_id", "policy", "episode_idx"]).reset_index(drop=True)
        m_df.to_csv(metrics_csv, index=False)
        e_df.to_csv(ep_csv, index=False)
        written_manifest = dict(
            expected_manifest,
            csv_sha256=sha256_file(metrics_csv),
            extra_files_sha256={ep_csv.name: sha256_file(ep_csv)},
        )
        manifest_json.write_text(json.dumps(written_manifest, indent=2) + "\n", encoding="utf-8")

    # Fail-closed provenance validation (verifies both metrics CSV and reused episode CSV)
    m_df = validate_cached_metrics(
        metrics_csv, manifest_json, expected_manifest,
        expected_ids=panel_ids, allowed_separators=["COMPARATOR_HEX_NON_DLP"],
        extra_files={ep_csv.name: ep_csv},
    )
    e_df = pd.read_csv(ep_csv)

    dlp_m = panel.merge(m_df[m_df["instance_id"] != "COMPARATOR_HEX_NON_DLP"], on="instance_id", how="inner")
    hex_row = m_df[m_df["instance_id"] == "COMPARATOR_HEX_NON_DLP"].to_dict(orient="records")

    # Concordance across aggregation definitions & policies
    def pair_rho(c1: str, c2: str) -> dict:
        s = dlp_m[[c1, c2]].dropna()
        return {"n": int(len(s)), "spearman_rho": round(float(spearmanr(s[c1], s[c2]).statistic), 4)} if len(s) >= 4 else {"n": int(len(s)), "spearman_rho": None}

    ep_status_counts = {}
    for pol in ("random", "uct"):
        sub_e = e_df[(e_df["policy"] == pol) & (e_df["instance_id"] != "COMPARATOR_HEX_NON_DLP")]
        ep_status_counts[pol] = {str(k): int(v) for k, v in sub_e["status"].value_counts().items()}

    # Figure 6: Policy sensitivity (Random vs Fixed-Iter UCT) & Move-weighted vs Episode-balanced BF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    s1 = dlp_m[["rand_bf_ep_balanced_mean", "uct_bf_ep_balanced_mean", "source_backed_family"]].dropna()
    ax1.scatter(s1["rand_bf_ep_balanced_mean"], s1["uct_bf_ep_balanced_mean"], alpha=0.75, s=30, c="#1f77b4")
    lo_v = max(1.0, min(s1["rand_bf_ep_balanced_mean"].min(), s1["uct_bf_ep_balanced_mean"].min()) * 0.8)
    hi_v = max(s1["rand_bf_ep_balanced_mean"].max(), s1["uct_bf_ep_balanced_mean"].max()) * 1.2
    ax1.plot([lo_v, hi_v], [lo_v, hi_v], "--", color="#555555", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Random Policy Episode-Balanced Mean BF")
    ax1.set_ylabel("Fixed-Iter UCT (64 iters/move) Episode-Balanced Mean BF")
    r_bf = pair_rho("rand_bf_ep_balanced_mean", "uct_bf_ep_balanced_mean")["spearman_rho"]
    ax1.set_title(f"A. Random vs Fixed-Iter UCT BF (n={len(s1)}, rho={r_bf})")
    ax1.grid(True, which="both", alpha=0.25)

    s2 = dlp_m[["rand_rmst_200", "uct_rmst_200"]].dropna()
    ax2.scatter(s2["rand_rmst_200"], s2["uct_rmst_200"], alpha=0.75, s=30, c="#d62728")
    ax2.plot([0, 205], [0, 205], "--", color="#555555", lw=1.0)
    ax2.set_xlabel("Random Policy RMST(200 plies)")
    ax2.set_ylabel("Fixed-Iter UCT RMST(200 plies)")
    r_len = pair_rho("rand_rmst_200", "uct_rmst_200")["spearman_rho"]
    ax2.set_title(f"B. Random vs Fixed-Iter UCT Length RMST(200) (n={len(s2)}, rho={r_len})")
    ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_gate1_5_policy_and_censoring.png", dpi=180)
    plt.close()

    summary = {
        "config_sha256": cfg_sha,
        "panel_dlp_n": int(len(dlp_m)),
        "panel_families_represented": int(dlp_m["source_backed_family"].nunique()),
        "panel_family_counts": {str(k): int(v) for k, v in dlp_m["source_backed_family"].value_counts().items()},
        "episode_status_counts_dlp": ep_status_counts,
        "rank_concordance": {
            "rand_move_median_vs_ep_balanced_median": pair_rho("rand_bf_move_median", "rand_bf_ep_balanced_median"),
            "rand_move_median_vs_ep_balanced_mean": pair_rho("rand_bf_move_median", "rand_bf_ep_balanced_mean"),
            "rand_move_median_vs_init_bf": pair_rho("rand_bf_move_median", "rand_bf_init"),
            "rand_vs_uct_move_median_bf": pair_rho("rand_bf_move_median", "uct_bf_move_median"),
            "rand_vs_uct_ep_balanced_mean_bf": pair_rho("rand_bf_ep_balanced_mean", "uct_bf_ep_balanced_mean"),
            "rand_vs_uct_early_bf": pair_rho("rand_bf_early_mean", "uct_bf_early_mean"),
            "rand_vs_uct_rmst_200": pair_rho("rand_rmst_200", "uct_rmst_200"),
        },
        "target_ast_vs_bf_correlations_by_aggregation_and_policy": {
            "random_move_median": target_corrs(dlp_m, "rand_bf_move_median"),
            "random_ep_balanced_median": target_corrs(dlp_m, "rand_bf_ep_balanced_median"),
            "random_ep_balanced_mean": target_corrs(dlp_m, "rand_bf_ep_balanced_mean"),
            "random_init_bf": target_corrs(dlp_m, "rand_bf_init"),
            "random_early_1_20": target_corrs(dlp_m, "rand_bf_early_mean"),
            "random_mid_21_60": target_corrs(dlp_m, "rand_bf_mid_mean"),
            "uct_move_median": target_corrs(dlp_m, "uct_bf_move_median"),
            "uct_ep_balanced_median": target_corrs(dlp_m, "uct_bf_ep_balanced_median"),
            "uct_ep_balanced_mean": target_corrs(dlp_m, "uct_bf_ep_balanced_mean"),
            "uct_early_1_20": target_corrs(dlp_m, "uct_bf_early_mean"),
        },
        "hex_separate_comparator": hex_row[0] if hex_row else None,
    }
    (RES_DIR / "gate1_5_policy_panel_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
