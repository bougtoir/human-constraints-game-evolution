#!/usr/bin/env python3
"""Export manuscript Tables 1-4 and all reported summary numbers dynamically from canonical outputs.

Zero hardcoded statistical estimates: every number is read directly from frozen canonical
JSON/CSV outputs under results/ and data/processed/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
PROT = ROOT / "protocols"
OUT = RES / "exported_tables"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    canon = json.loads((RES / "canonical_summary.json").read_text(encoding="utf-8"))
    het = json.loads((RES / "gate1_5_family_heterogeneity_summary.json").read_text(encoding="utf-8"))
    g2 = json.loads((RES / "gate2_closure_summary.json").read_text(encoding="utf-8"))
    pb = json.loads((RES / "gate2_predictive_benchmark_summary.json").read_text(encoding="utf-8"))
    collins = json.loads((RES / "gate1_5_collins_closure_summary.json").read_text(encoding="utf-8"))
    pol = json.loads((RES / "gate1_5_policy_panel_summary.json").read_text(encoding="utf-8"))
    fam_df = pd.read_csv(RES / "family_effects.csv")
    attr_df = pd.read_csv(PROC / "attrition_table.csv")

    cd = canon["cohort_and_episode_reconciliation"]
    est = {(r["sample"], r["estimand"]): r for r in het["primary_estimands_table"]}
    nd = het["near_duplicate_deduplication"]
    s40 = g2["same40_policy_audit"]
    p539 = g2["primary_539_estimands"]
    ef = pb["exact_fingerprint_groupkfold_10"]
    st = pb["near_duplicate_struct_tuple_groupkfold_10"]
    off = pb["official_ludii_concepts_benchmark"]
    unk = g2["contextual_unknown_share_summary"]
    lofo = het["lofo_ast_bf_ranges"]
    c_audit = collins["dataset_audit"]
    c_res = collins["primary_and_secondary_nested_grouped_results"]
    c_10f = c_res["log1p_time_read_game_10fold"]
    c_lofo = c_res["log1p_time_read_family_lofo"]
    c_joint = c_res["log1p_time_read_joint_new_game_and_new_participant"]
    pol_agree = pol["rank_concordance"]["rand_vs_uct_ep_balanced_mean_bf"]["spearman_rho"]
    n_panel = int(pol["panel_dlp_n"])
    n_uct_excl = n_panel - int(s40["n_uct_valid"])
    attr_counts = dict(zip(attr_df["stage_id"], attr_df["n_remaining"]))

    # Table 1
    t1 = pd.DataFrame([
        {"stage_or_quantity": "DLP catalogue total", "value": int(attr_counts["01_total_dlp_sql_games"])},
        {"stage_or_quantity": "Eligible deterministic 2-player games", "value": cd["n_eligible_primary"]},
        {"stage_or_quantity": "Valid finite branching summaries (Primary N)", "value": cd["n_valid_branching"]},
        {"stage_or_quantity": "Valid rough B^D heuristic summaries", "value": cd["n_valid_bd_approx"]},
        {"stage_or_quantity": "Observed/Described eligible", "value": cd["n_observed_described_eligible"]},
        {"stage_or_quantity": "Observed/Described valid BF", "value": cd["n_observed_described_valid_bf"]},
        {"stage_or_quantity": "Mancala sowing valid BF", "value": cd["n_mancala_valid_bf"]},
        {"stage_or_quantity": "Excluding Mancala valid BF", "value": cd["n_excluding_mancala_valid_bf"]},
        {"stage_or_quantity": "Episodes requested", "value": cd["episodes_requested_total"]},
        {"stage_or_quantity": "Episodes accepted", "value": cd["episodes_included_total"]},
        {"stage_or_quantity": "Episodes completed", "value": cd["episodes_completed_total"]},
        {"stage_or_quantity": "Episodes 200-ply right-censored", "value": cd["episodes_ply_cap_censored_total"]},
        {"stage_or_quantity": "Pooled 200-ply censoring rate", "value": round(cd["pooled_episode_censor_rate"], 6)},
        {"stage_or_quantity": "Per-game mean censoring rate", "value": round(cd["per_game_mean_censor_rate"], 6)},
        {"stage_or_quantity": "Episodes wall-clock interrupted", "value": cd["episodes_wallclock_timed_out_total"]},
        {"stage_or_quantity": "Episodes not started", "value": cd["episodes_not_started_total"]},
        {"stage_or_quantity": "Alpha-normalized AST groups", "value": pb["n_unique_exact_fp_clusters"]},
        {"stage_or_quantity": "Non-singleton alpha-normalized groups", "value": pb["n_non_singleton_alpha_norm_groups"]},
        {"stage_or_quantity": "Structural-tuple groups", "value": pb["n_unique_struct_tuple_clusters"]},
        {"stage_or_quantity": "Official 15 static concepts matched N", "value": off["matched_n"]},
        {"stage_or_quantity": "Official matched alpha-normalized groups", "value": off["unique_exact_fp_clusters_in_matched"]},
    ])
    t1.to_csv(OUT / "Table_1_corpus_attrition.csv", index=False)

    # Table 2
    t2_rows = []
    for label, key in [
        ("Pooled Spearman (all valid BF)", ("all_valid_bf", "pooled")),
        ("Pooled Spearman (excluding Mancala)", ("excluding_mancala", "pooled")),
        ("Linear board + 13 mechanism-stratum FE", ("all_valid_bf", "board_plus_family_fe")),
        ("Nonlinear board + 13 mechanism-stratum FE", ("all_valid_bf", "board_nonlinear_plus_family_fe")),
        ("Board + FE (excluding Mancala)", ("excluding_mancala", "board_plus_family_fe")),
        ("Board + FE (Observed/Described stratum)", ("observed_or_described_stratum", "board_plus_family_fe")),
    ]:
        r = est[key]
        t2_rows.append({
            "specification": label,
            "n_games": r["n_games"],
            "estimate": r["estimate"],
            "cluster_ci95_lo": r["family_cluster_boot_ci95_lo"],
            "cluster_ci95_hi": r["family_cluster_boot_ci95_hi"],
            "n_clusters": r["n_families"],
        })
    t2_rows.append({
        "specification": "Board + FE (alpha-normalized dedup.)",
        "n_games": nd["n_unique_canonical_ast_fp16"],
        "estimate": nd["dedup_fp_board_family_fe_rho"],
        "cluster_ci95_lo": None,
        "cluster_ci95_hi": None,
        "n_clusters": len(fam_df),
    })
    t2_rows.append({
        "specification": "LOFO point range (13 strata; min/max, not CI)",
        "n_games": None,
        "estimate": None,
        "cluster_ci95_lo": lofo["board_plus_family_fe_min"],
        "cluster_ci95_hi": lofo["board_plus_family_fe_max"],
        "n_clusters": len(fam_df),
    })
    pd.DataFrame(t2_rows).to_csv(OUT / "Table_2_ast_bf_correlations.csv", index=False)

    # Table 3
    eg = p539["exec_gen_share"]["board_family_fe_partial"]
    er = p539["exec_log_rest_gen_ratio"]["board_family_fe_partial"]
    es = p539["exec_rest_share"]["board_family_fe_partial"]
    t3 = pd.DataFrame([
        {"domain": "Rubric v2 (N=539, Board+FE)", "metric": "exec_gen_share", "estimate": eg["point"], "ci95_lo": eg["ci_low"], "ci95_hi": eg["ci_high"], "abs_r2_base": None, "abs_r2_aug": None},
        {"domain": "Rubric v2 (N=539, Board+FE)", "metric": "exec_log_rest_gen_ratio", "estimate": er["point"], "ci95_lo": er["ci_low"], "ci95_hi": er["ci_high"], "abs_r2_base": None, "abs_r2_aug": None},
        {"domain": "Rubric v2 (N=539, Board+FE)", "metric": "exec_rest_share", "estimate": es["point"], "ci95_lo": es["ci_low"], "ci95_hi": es["ci_high"], "abs_r2_base": None, "abs_r2_aug": None},
        {"domain": "Collins (2026) 10-fold game-grouped", "metric": "log1p_time_read_delta_r2", "estimate": c_10f["delta_r2"], "ci95_lo": c_10f["crossed_ci95_delta_r2"][0], "ci95_hi": c_10f["crossed_ci95_delta_r2"][1], "abs_r2_base": c_10f["r2_base"], "abs_r2_aug": c_10f["r2_aug"]},
        {"domain": "Collins (2026) 11-family LOFO", "metric": "log1p_time_read_delta_r2", "estimate": c_lofo["delta_r2"], "ci95_lo": c_lofo["crossed_ci95_delta_r2"][0], "ci95_hi": c_lofo["crossed_ci95_delta_r2"][1], "abs_r2_base": c_lofo["r2_base"], "abs_r2_aug": c_lofo["r2_aug"]},
        {"domain": "Collins (2026) joint unseen holdout", "metric": "log1p_time_read_delta_r2", "estimate": c_joint["delta_r2"], "ci95_lo": None, "ci95_hi": None, "abs_r2_base": c_joint["r2_base"], "abs_r2_aug": c_joint["r2_aug"]},
    ])
    t3.to_csv(OUT / "Table_3_rubric_v2_and_collins.csv", index=False)

    # Table 4
    t4 = pd.DataFrame([
        {"cohort": f"Full N={pb['n_games']} ({pb['n_unique_exact_fp_clusters']} alpha-norm grp)", "model": "Base (Board + 13 strata)", "r2": ef["board_family"]},
        {"cohort": f"Full N={pb['n_games']} (alpha-norm)", "model": "Base + AST", "r2": ef["board_family_plus_ast"]},
        {"cohort": f"Full N={pb['n_games']} (alpha-norm)", "model": "Base + Syntactic (Rubric v2)", "r2": ef["board_family_plus_contextual_only"]},
        {"cohort": f"Full N={pb['n_games']} (alpha-norm)", "model": "Base + AST + Syntactic", "r2": ef["board_family_plus_ast_plus_contextual"]},
        {"cohort": f"Full N={pb['n_games']} ({pb['n_unique_struct_tuple_clusters']} struct-tuple grp)", "model": "Base", "r2": st["board_family"]},
        {"cohort": f"Full N={pb['n_games']} (struct-tuple)", "model": "Base + AST", "r2": st["board_family_plus_ast"]},
        {"cohort": f"Full N={pb['n_games']} (struct-tuple)", "model": "Base + Syntactic", "r2": st["board_family_plus_contextual_only"]},
        {"cohort": f"Full N={pb['n_games']} (struct-tuple)", "model": "Base + AST + Syntactic", "r2": st["board_family_plus_ast_plus_contextual"]},
        {"cohort": f"Official Matched N={off['matched_n']} ({off['unique_exact_fp_clusters_in_matched']} grp)", "model": "Base", "r2": off["cv_r2_board_family"]},
        {"cohort": f"Official Matched N={off['matched_n']}", "model": "Base + Official 15 Static Concepts", "r2": off["cv_r2_base_plus_official"]},
        {"cohort": f"Official Matched N={off['matched_n']}", "model": "Base + Official + AST", "r2": off["cv_r2_base_plus_official_plus_ast"]},
        {"cohort": f"Official Matched N={off['matched_n']}", "model": "Base + Official + Syntactic", "r2": off["cv_r2_base_plus_official_plus_ctx"]},
        {"cohort": f"Official Matched N={off['matched_n']}", "model": "Base + Official + AST + Syntactic", "r2": off["cv_r2_base_plus_official_plus_ast_and_ctx"]},
    ])
    t4.to_csv(OUT / "Table_4_grouped_cv_benchmarks.csv", index=False)

    # Consolidated machine-readable summary of every reported manuscript number
    reported = {
        "cohort": cd,
        "primary_correlations": {
            "pooled_all_539": est[("all_valid_bf", "pooled")],
            "pooled_excl_mancala_347": est[("excluding_mancala", "pooled")],
            "board_plus_fe_539": est[("all_valid_bf", "board_plus_family_fe")],
            "board_nonlinear_plus_fe_539": est[("all_valid_bf", "board_nonlinear_plus_family_fe")],
            "board_plus_fe_excl_mancala_347": est[("excluding_mancala", "board_plus_family_fe")],
            "board_plus_fe_obs_desc_519": est[("observed_or_described_stratum", "board_plus_family_fe")],
            "dedup_alpha_norm_525": nd["dedup_fp_board_family_fe_rho"],
            "lofo_point_range": [lofo["board_plus_family_fe_min"], lofo["board_plus_family_fe_max"]],
        },
        "uct_policy_sensitivity": {
            "panel_n": n_panel,
            "uct_valid_n": s40["n_uct_valid"],
            "uct_excluded_n": n_uct_excl,
            "uct_four_accepted_n": s40["uct_four_accepted_episodes_completed_plus_censored_n"],
            "uct_four_uncensored_n": s40["uct_four_fully_completed_without_censoring_n"],
            "missingness_profile": s40["missingness_profile"],
            "same40_random_board_fe": s40["same40_random_ep_mean"]["board_family_fe"],
            "same40_uct_board_fe": s40["same40_uct_ep_mean"]["board_family_fe"],
            "ep_balanced_bf_rank_agreement": pol_agree,
        },
        "rubric_v2": {
            "ctx_unknown_share_summary": unk,
            "exec_gen_share_board_fe": eg,
            "exec_log_rest_gen_ratio_board_fe": er,
            "exec_rest_share_board_fe": es,
        },
        "grouped_cv_benchmarks": {
            "full_539_exact_fp": ef,
            "full_539_struct_tuple": st,
            "official_235_matched": {
                "matched_n": off["matched_n"],
                "groups": off["unique_exact_fp_clusters_in_matched"],
                "base": off["cv_r2_board_family"],
                "plus_official": off["cv_r2_base_plus_official"],
                "plus_official_ast": off["cv_r2_base_plus_official_plus_ast"],
                "plus_official_ctx": off["cv_r2_base_plus_official_plus_ctx"],
                "plus_official_both": off["cv_r2_base_plus_official_plus_ast_and_ctx"],
            },
        },
        "collins_external_check": {
            "dataset_audit": c_audit,
            "ten_fold_game_grouped": c_10f,
            "lofo_11_family": c_lofo,
            "joint_unseen": c_joint,
        },
        "canonical_output_sha256": {
            rel: sha256_file(ROOT / rel)
            for rel in [
                "results/gate2_group_fold_ledger_539.csv",
                "results/gate2_predictive_benchmark_summary.json",
                "results/canonical_summary.json",
                "results/gate1_5_family_heterogeneity_summary.json",
                "results/gate1_5_collins_closure_summary.json",
                "results/gate2_closure_summary.json",
            ]
        },
    }
    (OUT / "manuscript_reported_numbers.json").write_text(
        json.dumps(reported, indent=2), encoding="utf-8"
    )
    print(f"Exported Tables 1-4 and manuscript_reported_numbers.json to {OUT}")


if __name__ == "__main__":
    main()
