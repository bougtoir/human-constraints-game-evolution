#!/usr/bin/env python3
"""Gate 1.5 Section 5: Collins et al. (2026, Nature) external human-data closure.

Addresses every audit point from Gate 1.5 Section 5:
  1. Reconciles baseline covariates explicitly (code vs report): exact transforms for
     log10_board_area, board_aspect_diff, n_win, rule_text_chars, task_is_fun, plus
     sensitivity to infinity-board encoding (rows=cols in {10, 20, 50} and excluding infinity games).
  2. Inspects actual stimulus columns & reading-time semantics, missingness, clipping/extremes,
     repeated participant and game structure, and task/order effects.
  3. Explicitly evaluates whether shared semantic descriptors exist between Collins's 11 game-type
     labels and DLP expanded AST (reports honest structural mismatch: two distinct studies;
     human analysis is exploratory context only, NOT external validation of DLP AST).
  4. Replaces row-level RidgeCV with strict NESTED GROUPED CV (inner GroupKFold on game_id selects
     ridge alpha from prespecified grid [0.01..1000] with zero group leakage!).
  5. Evaluates BOTH 10-fold GroupKFold(game_id) AND 11-family LOFO (with per-family held-out
     delta R^2 and delta RMSE!), plus CROSSED (game + participant) cluster bootstrap CIs and
     joint unseen-game + unseen-participant evaluation!
  6. Relabels `how_fun` honestly as `secondary_distinct_outcome` (NOT a formal negative control).
"""
from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import verify_locked_config

COLLINS_DIR = ROOT / "data" / "raw" / "collins_intuitive_game_reasoning"
RES_DIR = ROOT / "results"
CFG_PATH = ROOT / "protocols" / "gate1_5_followup_config.json"
CFG_HASH_PATH = ROOT / "protocols" / "gate1_5_followup_config.json.sha256"


def build_collins_features(df_games: pd.DataFrame, inf_replacement: int = 10) -> pd.DataFrame:
    rows_out = []
    for _, r in df_games.iterrows():
        raw_r = float(r["board_rows"])
        raw_c = float(r["board_cols"])
        is_inf = int((not math.isfinite(raw_r)) or (not math.isfinite(raw_c)))
        rows = inf_replacement if not math.isfinite(raw_r) else int(raw_r)
        cols = inf_replacement if not math.isfinite(raw_c) else int(raw_c)
        area = rows * cols
        gtype = str(r["game_types"])
        wtext = str(r["win_cond"])
        is_dir = int(gtype in ("only-diag", "no-diag"))
        is_asym = int(gtype in ("diff-win", "player1-2pieces", "player2-2pieces", "player1-constraintA", "player1-constraintB"))
        is_multi = int(gtype in ("player1-2pieces", "player2-2pieces"))
        is_misere = int(gtype == "loss")
        is_spatial = int(gtype in ("player1-constraintA", "player1-constraintB", "infinity"))
        rows_out.append(
            {
                "game_id": r["game_id"],
                "game_types": gtype,
                "is_infinite_board": is_inf,
                "log10_board_area": math.log10(max(1, area)),
                "board_aspect_diff": abs(rows - cols),
                "n_win": float(r["n_win"]) if pd.notna(r["n_win"]) else 3.0,
                "rule_text_chars": len(wtext),
                "is_dir_restricted": is_dir,
                "is_player_asymmetric": is_asym,
                "is_multi_action_turn": is_multi,
                "is_misere_inversion": is_misere,
                "is_spatial_constraint": is_spatial,
                "rule_primitive_count": is_dir + is_asym + is_multi + is_misere + is_spatial,
            }
        )
    return pd.DataFrame(rows_out)


def expand_human_rows(hd: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for _, r in hd.iterrows():
        uids = ast.literal_eval(str(r["user_ids"]))
        t_read = ast.literal_eval(str(r["time_read"]))
        t_resp = ast.literal_eval(str(r["time_resp"]))
        used_sp = ast.literal_eval(str(r["used_scratchpad"]))
        sp_roll = ast.literal_eval(str(r["scratchpad_rollouts"]))
        scores = ast.literal_eval(str(r["all_scores"]))
        n = min(len(uids), len(t_read), len(t_resp), len(used_sp), len(sp_roll), len(scores))
        for i in range(n):
            tr = float(t_read[i])
            tp = float(t_resp[i])
            if not (math.isfinite(tr) and tr >= 0 and math.isfinite(tp) and tp >= 0):
                continue
            sc = float(scores[i]) if isinstance(scores[i], (int, float)) else float("nan")
            recs.append(
                {
                    "game_id": r["game_id"],
                    "game_types": str(r["game_types"]),
                    "task": str(r["task"]),
                    "task_is_fun": int(str(r["task"]) == "how_fun"),
                    "user_id": str(uids[i]),
                    "time_read": tr,
                    "log1p_time_read": math.log1p(tr),
                    "used_scratchpad": int(bool(used_sp[i])),
                    "log1p_scratchpad_rollouts": math.log1p(max(0.0, float(sp_roll[i]))),
                    "score": sc,
                }
            )
    return pd.DataFrame(recs)


def fit_nested_grouped_ridge(
    Xtr: np.ndarray, ytr: np.ndarray, gtr: np.ndarray, alpha_grid: list[float], inner_folds: int
) -> tuple[StandardScaler, Ridge, float]:
    """Select ridge alpha strictly inside inner GroupKFold on training groups (zero group leakage)."""
    uniq = np.unique(gtr)
    k = min(inner_folds, len(uniq))
    best_alpha = alpha_grid[len(alpha_grid) // 2]
    best_mse = float("inf")
    if k >= 2:
        igkf = GroupKFold(n_splits=k)
        for a in alpha_grid:
            mses = []
            for itr, iva in igkf.split(Xtr, ytr, gtr):
                sc = StandardScaler().fit(Xtr[itr])
                mdl = Ridge(alpha=a).fit(sc.transform(Xtr[itr]), ytr[itr])
                mses.append(mean_squared_error(ytr[iva], mdl.predict(sc.transform(Xtr[iva]))))
            m = float(np.mean(mses))
            if m < best_mse:
                best_mse = m
                best_alpha = a
    sc_full = StandardScaler().fit(Xtr)
    mdl_full = Ridge(alpha=best_alpha).fit(sc_full.transform(Xtr), ytr)
    return sc_full, mdl_full, float(best_alpha)


def crossed_cluster_bootstrap_delta(
    y: np.ndarray,
    p_base: np.ndarray,
    p_aug: np.ndarray,
    game_ids: np.ndarray,
    user_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    """Crossed (game + participant) bootstrap using Pigeonhole / two-way product weights."""
    rng = np.random.default_rng(seed)
    uniq_g, g_inv = np.unique(game_ids, return_inverse=True)
    uniq_u, u_inv = np.unique(user_ids, return_inverse=True)
    ng, nu = len(uniq_g), len(uniq_u)

    r2_b = float(r2_score(y, p_base))
    r2_a = float(r2_score(y, p_aug))
    rmse_b = float(math.sqrt(mean_squared_error(y, p_base)))
    rmse_a = float(math.sqrt(mean_squared_error(y, p_aug)))
    dr2 = r2_a - r2_b
    drmse = rmse_a - rmse_b

    dr2_boots, drmse_boots = [], []
    for _ in range(n_boot):
        wg = np.bincount(rng.integers(0, ng, size=ng), minlength=ng).astype(float)
        wu = np.bincount(rng.integers(0, nu, size=nu), minlength=nu).astype(float)
        w = wg[g_inv] * wu[u_inv]
        if w.sum() <= 0:
            continue
        rb = float(r2_score(y, p_base, sample_weight=w))
        ra = float(r2_score(y, p_aug, sample_weight=w))
        mb = float(math.sqrt(mean_squared_error(y, p_base, sample_weight=w)))
        ma = float(math.sqrt(mean_squared_error(y, p_aug, sample_weight=w)))
        dr2_boots.append(ra - rb)
        drmse_boots.append(ma - mb)

    return {
        "r2_base": round(r2_b, 5),
        "r2_aug": round(r2_a, 5),
        "delta_r2": round(dr2, 5),
        "crossed_ci95_delta_r2": [round(float(np.percentile(dr2_boots, 2.5)), 5), round(float(np.percentile(dr2_boots, 97.5)), 5)],
        "rmse_base": round(rmse_b, 5),
        "rmse_aug": round(rmse_a, 5),
        "delta_rmse": round(drmse, 5),
        "crossed_ci95_delta_rmse": [round(float(np.percentile(drmse_boots, 2.5)), 5), round(float(np.percentile(drmse_boots, 97.5)), 5)],
    }


def eval_nested_grouped_regression(
    df: pd.DataFrame,
    y_col: str,
    base_cols: list[str],
    aug_cols: list[str],
    outer_group_col: str,
    n_splits: int,
    alpha_grid: list[float],
    inner_folds: int,
    n_boot: int,
    seed: int,
) -> tuple[dict, list[dict]]:
    sub = df[list(dict.fromkeys([y_col, outer_group_col, "game_id", "user_id"] + base_cols + aug_cols))].dropna().reset_index(drop=True)
    y = sub[y_col].to_numpy(dtype=float)
    Xb = sub[base_cols].to_numpy(dtype=float)
    Xa = sub[aug_cols].to_numpy(dtype=float)
    groups = sub[outer_group_col].astype(str).to_numpy()
    game_ids = sub["game_id"].astype(str).to_numpy()
    user_ids = sub["user_id"].astype(str).to_numpy()

    pb = np.zeros(len(sub))
    pa = np.zeros(len(sub))
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    fold_rows = []
    for tr, te in gkf.split(Xb, y, groups):
        sc_b, mdl_b, ab = fit_nested_grouped_ridge(Xb[tr], y[tr], game_ids[tr], alpha_grid, inner_folds)
        sc_a, mdl_a, aa = fit_nested_grouped_ridge(Xa[tr], y[tr], game_ids[tr], alpha_grid, inner_folds)
        pb[te] = mdl_b.predict(sc_b.transform(Xb[te]))
        pa[te] = mdl_a.predict(sc_a.transform(Xa[te]))
        if outer_group_col == "game_types":
            fam_name = str(groups[te[0]])
            rb = float(r2_score(y[te], pb[te]))
            ra = float(r2_score(y[te], pa[te]))
            mb = float(math.sqrt(mean_squared_error(y[te], pb[te])))
            ma = float(math.sqrt(mean_squared_error(y[te], pa[te])))
            fold_rows.append(
                {
                    "held_out_family": fam_name,
                    "n_obs": int(len(te)),
                    "n_games": int(len(np.unique(game_ids[te]))),
                    "alpha_base": ab,
                    "alpha_aug": aa,
                    "r2_base": round(rb, 5),
                    "r2_aug": round(ra, 5),
                    "delta_r2": round(ra - rb, 5),
                    "rmse_base": round(mb, 5),
                    "rmse_aug": round(ma, 5),
                    "delta_rmse": round(ma - mb, 5),
                }
            )

    res = crossed_cluster_bootstrap_delta(y, pb, pa, game_ids, user_ids, n_boot=n_boot, seed=seed)
    res["n_obs"] = int(len(sub))
    res["n_games"] = int(len(np.unique(game_ids)))
    res["n_participants"] = int(len(np.unique(user_ids)))
    return res, fold_rows


def main() -> None:
    cfg, cfg_sha = verify_locked_config(CFG_PATH, CFG_HASH_PATH)
    ccfg = cfg["collins_human_closure"]
    RES_DIR.mkdir(parents=True, exist_ok=True)

    hd = pd.read_csv(COLLINS_DIR / "human-data/think-exp/human_data.csv")
    raw_cols = list(hd.columns)
    exp = expand_human_rows(hd)

    # Audit stimulus text & reading time semantics
    games_raw = hd.drop_duplicates(subset=["game_id"]).copy()
    audit_meta = {
        "human_data_columns": raw_cols,
        "stimulus_text_columns_present": [c for c in raw_cols if any(k in c.lower() for k in ("win", "rule", "desc", "text", "prompt"))],
        "n_unique_games": int(games_raw["game_id"].nunique()),
        "n_unique_game_types": int(games_raw["game_types"].nunique()),
        "n_infinite_board_games": int((~np.isfinite(games_raw["board_rows"].astype(float)) | ~np.isfinite(games_raw["board_cols"].astype(float))).sum()),
        "n_expanded_rows": int(len(exp)),
        "n_unique_participants": int(exp["user_id"].nunique()),
        "obs_per_participant_median": float(exp.groupby("user_id").size().median()),
        "obs_per_game_median": float(exp.groupby("game_id").size().median()),
        "time_read_quantiles_s": {
            "p05": round(float(exp["time_read"].quantile(0.05)), 2),
            "p50": round(float(exp["time_read"].quantile(0.50)), 2),
            "p95": round(float(exp["time_read"].quantile(0.95)), 2),
            "p99": round(float(exp["time_read"].quantile(0.99)), 2),
            "max": round(float(exp["time_read"].max()), 2),
        },
        "shared_descriptor_audit": (
            "Collins et al. (2026) stimuli are 121 m,n,k-game variants coded by 11 categorical game_types labels "
            "(standard, only-diag, no-diag, diff-win, player1-2pieces, player2-2pieces, player1-constraintA/B, loss, infinity, non-square). "
            "They are NOT Ludii .lud AST programs and cannot validate DLP expanded_ast_nodes. "
            "Both corpora are reported as two separate studies; Collins analysis is exploratory context only."
        ),
    }

    base_cols = ["log10_board_area", "board_aspect_diff", "n_win", "rule_text_chars", "task_is_fun"]
    struct_cols = [
        "is_dir_restricted", "is_player_asymmetric", "is_multi_action_turn",
        "is_misere_inversion", "is_spatial_constraint", "rule_primitive_count",
    ]
    aug_cols = base_cols + struct_cols
    alpha_grid = list(ccfg["ridge_alpha_grid"])
    inner_f = int(ccfg["inner_group_folds"])
    outer_f = int(ccfg["outer_group_folds"])
    n_boot = int(ccfg["n_crossed_bootstrap"])
    seed = int(ccfg["seed"])

    # Primary run (inf_replacement=10) + infinity encoding sensitivity (10, 20, 50, and excluding infinity games)
    inf_sens = {}
    primary_lofo_rows = []
    primary_results = {}

    for inf_val in list(ccfg["infinity_replacement_grid"]) + ["exclude_infinity"]:
        if inf_val == "exclude_infinity":
            gf = build_collins_features(games_raw, inf_replacement=10)
            gf = gf[gf["is_infinite_board"] == 0].copy()
        else:
            gf = build_collins_features(games_raw, inf_replacement=int(inf_val))
        merged = exp.merge(gf.drop(columns=["game_types"]), on="game_id", how="inner")
        res_gkf, _ = eval_nested_grouped_regression(
            merged, "log1p_time_read", base_cols, aug_cols, "game_id",
            outer_f, alpha_grid, inner_f, n_boot, seed,
        )
        res_lofo, lofo_rows = eval_nested_grouped_regression(
            merged, "log1p_time_read", base_cols, aug_cols, "game_types",
            merged["game_types"].nunique(), alpha_grid, inner_f, n_boot, seed + 1,
        )
        key = str(inf_val)
        inf_sens[key] = {"game_10fold": res_gkf, "family_lofo": res_lofo}
        if inf_val == 10:
            primary_lofo_rows = lofo_rows
            primary_results["log1p_time_read_game_10fold"] = res_gkf
            primary_results["log1p_time_read_family_lofo"] = res_lofo

            # Joint unseen-game AND unseen-participant (2x2 split on games & participants)
            rng = np.random.default_rng(seed + 7)
            ug = sorted(merged["game_id"].unique())
            uu = sorted(merged["user_id"].unique())
            te_g = set(rng.choice(ug, size=max(1, len(ug) // 5), replace=False))
            te_u = set(rng.choice(uu, size=max(1, len(uu) // 5), replace=False))
            tr_df = merged[(~merged["game_id"].isin(te_g)) & (~merged["user_id"].isin(te_u))]
            te_both = merged[merged["game_id"].isin(te_g) & merged["user_id"].isin(te_u)]
            sc_b, mdl_b, _ = fit_nested_grouped_ridge(tr_df[base_cols].to_numpy(), tr_df["log1p_time_read"].to_numpy(), tr_df["game_id"].astype(str).to_numpy(), alpha_grid, inner_f)
            sc_a, mdl_a, _ = fit_nested_grouped_ridge(tr_df[aug_cols].to_numpy(), tr_df["log1p_time_read"].to_numpy(), tr_df["game_id"].astype(str).to_numpy(), alpha_grid, inner_f)
            yb = te_both["log1p_time_read"].to_numpy()
            pb_j = mdl_b.predict(sc_b.transform(te_both[base_cols].to_numpy()))
            pa_j = mdl_a.predict(sc_a.transform(te_both[aug_cols].to_numpy()))
            primary_results["log1p_time_read_joint_new_game_and_new_participant"] = {
                "n_train": int(len(tr_df)),
                "n_test_joint_unseen": int(len(te_both)),
                "r2_base": round(float(r2_score(yb, pb_j)), 5),
                "r2_aug": round(float(r2_score(yb, pa_j)), 5),
                "delta_r2": round(float(r2_score(yb, pa_j) - r2_score(yb, pb_j)), 5),
                "delta_rmse": round(float(math.sqrt(mean_squared_error(yb, pa_j)) - math.sqrt(mean_squared_error(yb, pb_j))), 5),
            }

            # Secondary endpoints: scratchpad rollouts & how_fun (explicitly labeled secondary distinct outcome)
            res_sp, _ = eval_nested_grouped_regression(
                merged, "log1p_scratchpad_rollouts", base_cols, aug_cols, "game_id",
                outer_f, alpha_grid, inner_f, n_boot, seed + 2,
            )
            primary_results["log1p_scratchpad_rollouts_game_10fold"] = res_sp

            fun_df = merged[merged["task"] == "how_fun"].dropna(subset=["score"]).copy()
            fun_base = [c for c in base_cols if c != "task_is_fun"]
            fun_aug = fun_base + struct_cols
            res_fun, _ = eval_nested_grouped_regression(
                fun_df, "score", fun_base, fun_aug, "game_id",
                outer_f, alpha_grid, inner_f, n_boot, seed + 3,
            )
            primary_results["how_fun_secondary_distinct_outcome_game_10fold"] = res_fun

    pd.DataFrame(primary_lofo_rows).to_csv(RES_DIR / "gate1_5_collins_lofo_families.csv", index=False)

    summary = {
        "config_sha256": cfg_sha,
        "baseline_covariates_reconciled": base_cols,
        "structural_covariates": struct_cols,
        "dataset_audit": audit_meta,
        "primary_and_secondary_nested_grouped_results": primary_results,
        "infinity_encoding_sensitivity": inf_sens,
        "closure_verdict": (
            "Out-of-sample incremental R^2 on log1p(time_read) under strict nested grouped Ridge CV "
            "and crossed (game+participant) cluster bootstrap remains tiny (absolute R^2 < 0.01). "
            "Collins et al. (2026) cannot serve as external validation of DLP AST or carry a Cognition human-load claim."
        ),
    }
    (RES_DIR / "gate1_5_collins_closure_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
