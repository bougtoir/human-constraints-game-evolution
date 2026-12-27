#!/usr/bin/env python3
"""Build single-source-of-truth results/canonical_summary.json after fail-closed provenance validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.provenance import (
    build_cache_manifest,
    sha256_file,
    validate_cached_metrics,
    verify_locked_config,
)

PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"


def main() -> None:
    proto1, proto1_sha = verify_locked_config(
        ROOT / "protocols" / "gate1_frozen_protocol.json",
        ROOT / "protocols" / "gate1_frozen_protocol.json.sha256",
    )
    cfg15, cfg15_sha = verify_locked_config(
        ROOT / "protocols" / "gate1_5_followup_config.json",
        ROOT / "protocols" / "gate1_5_followup_config.json.sha256",
    )

    # Fail-closed validation of existing Gate 1D cache manifests (never forge/overwrite manifests here)
    reg_path = PROC_DIR / "eligible_instance_registry.csv"
    reg = pd.read_csv(reg_path)
    elig = reg[reg["eligible_primary"].astype(str).str.lower() == "true"]
    elig_ids = elig["instance_id"].astype(str).tolist()
    reg_sha = sha256_file(reg_path)
    java1_sha = sha256_file(ROOT / "java" / "LudiiBatchEvaluator.java")
    s07_sha = sha256_file(ROOT / "scripts" / "07_gate1d_comparative_analysis.py")
    ludii_commit = proto1["datasets"]["ludii_official_commit"]

    pilot_names = [
        "Go", "Shogi", "Chess", "Xiangqi", "Makruk",
        "English Draughts", "Oware", "Nine Men's Morris", "Alquerque", "Hnefatafl",
        "Konane", "Fanorona", "Fox and Geese", "Shatranj", "Surakarta",
    ]
    pilot_ids = elig[elig["game_name"].isin(pilot_names)].drop_duplicates(subset=["game_name"])["instance_id"].astype(str).tolist()

    validate_cached_metrics(
        csv_path=RES_DIR / "ludii_corpus_metrics.csv",
        manifest_path=RES_DIR / "ludii_corpus_metrics.manifest.json",
        expected_manifest=build_cache_manifest(
            protocol_sha256=proto1_sha,
            registry_sha256=reg_sha,
            java_evaluator_sha256=java1_sha,
            script_sha256=s07_sha,
            ludii_commit=ludii_commit,
            expected_ids=elig_ids,
            allowed_separators=[],
            seed=proto1["compute_budget"]["main_corpus_batch"]["seed"],
            extra={"batch": "main_corpus_batch", "per_game_ms": int(proto1["compute_budget"]["main_corpus_batch"]["per_game_ms"])},
        ),
        expected_ids=elig_ids,
        allowed_separators=[],
    )
    validate_cached_metrics(
        csv_path=RES_DIR / "ludii_pilot_uct_vs_random.csv",
        manifest_path=RES_DIR / "ludii_pilot_uct_vs_random.manifest.json",
        expected_manifest=build_cache_manifest(
            protocol_sha256=proto1_sha,
            registry_sha256=reg_sha,
            java_evaluator_sha256=java1_sha,
            script_sha256=s07_sha,
            ludii_commit=ludii_commit,
            expected_ids=pilot_ids,
            allowed_separators=["COMPARATOR_HEX_NON_DLP"],
            seed=proto1["compute_budget"]["pilot_uct_vs_random"]["seed"],
            extra={"batch": "pilot_uct_vs_random", "per_game_ms": int(proto1["compute_budget"]["pilot_uct_vs_random"]["per_game_ms"])},
        ),
        expected_ids=pilot_ids,
        allowed_separators=["COMPARATOR_HEX_NON_DLP"],
    )

    fam_sum = json.loads((RES_DIR / "gate1_5_family_heterogeneity_summary.json").read_text(encoding="utf-8"))
    rf_sum = json.loads((RES_DIR / "gate1_5_rule_function_summary.json").read_text(encoding="utf-8"))
    pol_sum = json.loads((RES_DIR / "gate1_5_policy_panel_summary.json").read_text(encoding="utf-8"))
    col_sum = json.loads((RES_DIR / "gate1_5_collins_closure_summary.json").read_text(encoding="utf-8"))
    g1b_sum = json.loads((PROC_DIR / "gate1b_registry_summary.json").read_text(encoding="utf-8"))
    g2_path = RES_DIR / "gate2_closure_summary.json"
    g2_sum = json.loads(g2_path.read_text(encoding="utf-8")) if g2_path.exists() else {}

    canonical = {
        "schema_version": "canonical_summary_gate2_v1",
        "single_source_of_truth": True,
        "gate1_protocol_sha256": proto1_sha,
        "gate1_5_config_sha256": cfg15_sha,
        "pinned_sources": cfg15["pinned_sources"],
        "protocol_amendment_history": cfg15["protocol_amendment_history"],
        "cohort_and_episode_reconciliation": fam_sum["reconciliation"],
        "attrition": g1b_sum["attrition"],
        "family_heterogeneity_key_estimands": {
            "primary_estimands_table": fam_sum["primary_estimands_table"],
            "lofo_ast_bf_ranges": fam_sum["lofo_ast_bf_ranges"],
            "equal_family_weighted_summaries": fam_sum["equal_family_weighted_summaries"],
            "near_duplicate_deduplication": fam_sum["near_duplicate_deduplication"],
            "pca_and_predictive_incremental": fam_sum["pca_and_predictive_incremental"],
        },
        "rule_function_pilot": {
            "pilot_n_instances": rf_sum["pilot_n_instances"],
            "pilot_n_families": rf_sum["pilot_n_families"],
            "annotation_feasibility": rf_sum["annotation_feasibility"],
            "pilot_exploratory_correlations_with_bf_median": rf_sum["pilot_exploratory_correlations_with_bf_median"],
            "matched_natural_pairs_count": rf_sum["matched_natural_pairs_count"],
            "matched_pairs_breakdown": rf_sum["matched_pairs_breakdown"],
        },
        "policy_and_censoring_panel": {
            "panel_dlp_n": pol_sum["panel_dlp_n"],
            "panel_families_represented": pol_sum["panel_families_represented"],
            "episode_status_counts_dlp": pol_sum["episode_status_counts_dlp"],
            "rank_concordance": pol_sum["rank_concordance"],
            "target_ast_vs_bf_correlations_by_aggregation_and_policy": pol_sum["target_ast_vs_bf_correlations_by_aggregation_and_policy"],
        },
        "collins_human_closure": {
            "baseline_covariates_reconciled": col_sum["baseline_covariates_reconciled"],
            "primary_and_secondary_nested_grouped_results": col_sum["primary_and_secondary_nested_grouped_results"],
            "closure_verdict": col_sum["closure_verdict"],
        },
        "gate2_closure": {
            "n_games_contextual_evaluated": g2_sum.get("n_games_evaluated"),
            "contextual_unknown_share_summary": g2_sum.get("contextual_unknown_share_summary"),
            "validation_120_contexts_agreement": g2_sum.get("validation_120_contexts_audit", {}).get("overall_agreement_lexical_vs_contextual"),
            "out_of_sample_cv_r2_all_539": g2_sum.get("out_of_sample_cv_r2_all_539"),
            "official_ludii_concepts_baseline": g2_sum.get("official_ludii_concepts_baseline"),
            "candidate_22_pairs_source_audit": g2_sum.get("candidate_22_pairs_source_audit"),
            "same40_policy_audit": g2_sum.get("same40_policy_audit"),
        },
        "gate1_5_overall_verdict": "CONDITIONAL_GO_NARROW_COMPUTATIONAL_PAPER",
        "gate2_overall_verdict": "CONDITIONAL_GO_MANUSCRIPT_BLUEPRINT_READY_AWAITING_AUTHOR_APPROVAL",
    }
    (RES_DIR / "canonical_summary.json").write_text(json.dumps(canonical, indent=2) + "\n", encoding="utf-8")
    print("Wrote results/canonical_summary.json after fail-closed Gate 1D cache verification.")


if __name__ == "__main__":
    main()
