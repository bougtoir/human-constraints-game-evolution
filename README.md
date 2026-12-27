# Rule Structure and Local Action Complexity in Traditional Board Games

Reproducible computational analysis code, frozen protocols, verified playout caches, and deterministic analytical-replay tests for comparing formal rule-description size (macro-expanded Ludii abstract syntax tree node count) against sampled local legal branching factor across traditional board games.

## 1. Scope and Epistemic Boundaries

- **Analytical cohort**: 540 eligible deterministic two-player perfect-information traditional board-game encodings in unmodified Ludii v1.3.14 (`539` with valid finite random-policy branching summaries; `537` with valid rough \(B^D\) heuristic values; `520` eligible / `519` valid in the Observed/Described sensitivity stratum; `192` Mancala sowing vs. `347` non-Mancala across `13` non-phylogenetic mechanism strata).
- **Modern encodings only**: All analyzed `.lud` files are modern Ludii v1.3.14 default encodings, not historically attested primary-source rulesets. No historical cultural-evolution or causal selection claim is made.
- **Analytical replay vs. fresh engine playout**: This repository verifies **deterministic analytical replay** from author-generated, SHA-256-verified Ludii v1.3.14 playout caches (`results/ludii_corpus_metrics.csv`, `results/gate1_5_policy_panel_metrics.csv`, `results/gate1_5_policy_panel_episodes.csv`). Fresh Java engine runs (especially unmodified Ludii UCT, which uses `ThreadLocalRandom` internally) are non-deterministic and will not reproduce byte-identical episode traces.

## 2. Third-Party Upstream Sources (Not Redistributed)

Third-party primary sources are **not** redistributed in this repository; each remains governed by its upstream license. Run `bash scripts/acquire_upstream_sources.sh` to fetch pinned, unmodified snapshots into `data/raw/` (gitignored):

| Source | Upstream URL | Pinned Tag / Commit | Upstream License | Purpose |
|---|---|---|---|---|
| Digital Ludeme Project (DLP) database | `https://github.com/Ludeme/DigitalLudemeProject` | `e6080396d76e29504167c29e7f35d76fa6bbbcb3` | MIT (upstream) | Catalogue metadata & evidence strata |
| Ludii General Game System (incl. `.lud` files & `LudiiGameConcepts.csv`) | `https://github.com/Ludeme/Ludii` | `v1.3.14` (`8ba67089dd65129c9256031f00c5a32b4618da76`) | CC BY-NC-ND 4.0 (upstream) | `.lud` AST parsing, Rubric v2, official 15 static concepts, optional Java build |
| Collins et al. (2026) public dataset | `https://github.com/collinskatie/intuitive-game-reasoning` | `9e52b3acf1a95f81e20d2e4644b01c219557e81e` | MIT (upstream) | Separate external behavioral reading-time check (121 `m,n,k` variants, 484 participants, 4,840 observations) |

Source checksums and acquisition metadata are recorded in `data/processed/source_manifest.csv`.

## 3. Environment & Quickstart (Deterministic Analytical Replay)

- **Python**: Python 3.10+ with dependencies in `requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`).
- **Java** *(optional, only for fresh engine playouts)*: OpenJDK 17+ (`javac -parameters`).

```bash
python3 -m pip install -r requirements.txt
bash scripts/acquire_upstream_sources.sh
bash scripts/run_analytical_replay.sh
```

`scripts/run_analytical_replay.sh` executes in exact order:
1. `python3 scripts/08_gate1_5_family_heterogeneity.py` -> corpus composition, linear/nonlinear OLS rank-residual associations, 13-cluster/game-level bootstrap, LOFO, deduplication (`results/gate1_5_family_heterogeneity_summary.json`, `results/family_effects.csv`).
2. `python3 scripts/10_gate1_5_policy_and_censoring.py --reuse-verified-cache` -> 72-game random vs. 64-iteration UCT policy sensitivity and horizon censoring (`results/gate1_5_policy_panel_summary.json`).
3. `python3 scripts/11_gate1_5_human_validation_closure.py` -> nested grouped Ridge CV and crossed bootstrap on Collins et al. (2026) (`results/gate1_5_collins_closure_summary.json`).
4. `python3 scripts/14_gate2_rule_function_closure.py` -> Rubric v2 syntactic head classification, deterministic 10-fold grouped Ridge CV (525 alpha-normalized groups; 522 structural-tuple groups), and official 15 static concept benchmark (`N=235`, `228` groups) (`results/gate2_closure_summary.json`, `results/gate2_group_fold_ledger_539.csv`, `results/gate2_predictive_benchmark_summary.json`).
5. `python3 scripts/12_build_canonical_summary.py` -> fail-closed cohort & episode reconciliation (`results/canonical_summary.json`).
6. `python3 scripts/build_figures.py` -> regenerates Figures 1–3 (`figures/Figure_1..3.{png,pdf,svg}`).
7. `python3 scripts/export_tables_and_numbers.py` -> exports Tables 1–4 CSVs and `results/exported_tables/manuscript_reported_numbers.json` dynamically from canonical outputs.
8. `python3 -m unittest discover -s tests -v` -> verifies all scientific invariants and SHA-256 parity against `results/expected_analytical_replay_manifest.json`.

## 4. Input-to-Output Correspondence

| Reported Artifact | Generating Script | Primary Canonical Inputs |
|---|---|---|
| Figure 1 (`Figure_1.{png,pdf,svg}`) | `scripts/build_figures.py` | `results/gate2_rule_function_539.csv`, `results/family_effects.csv`, `results/gate1_5_family_heterogeneity_summary.json` |
| Figure 2 (`Figure_2.{png,pdf,svg}`) | `scripts/build_figures.py` | `results/gate1_5_policy_panel_metrics.csv`, `results/gate2_closure_summary.json`, `results/canonical_summary.json` |
| Figure 3 (`Figure_3.{png,pdf,svg}`) | `scripts/build_figures.py` | `results/gate2_rule_function_539.csv`, `results/gate2_closure_summary.json`, `results/gate2_predictive_benchmark_summary.json` |
| Tables 1–4 (`results/exported_tables/Table_1..4_*.csv`) & `manuscript_reported_numbers.json` | `scripts/export_tables_and_numbers.py` | `results/canonical_summary.json`, `data/processed/attrition_table.csv`, `results/gate1_5_*_summary.json`, `results/gate2_*_summary.json` |

## 5. Known Limitations

- Pooled 200-ply random-playout censoring is `50.87%` (`2,714 / 5,335` accepted episodes); rough \(B^D\) products are crude secondary heuristics.
- Fixed 64-iteration UCT under a 20 s per-game guard yields valid summaries for `40 / 72` panel games (`32 / 72` excluded, including all Chess, Shogi, and Xiangqi panel entries); policy agreement is conditional on those 40 games.
- Rubric v2 leaves an average `11.45%` of all-context AST heads unclassified (`ctx_unknown_share`; `>20%` in `81` games) without human annotation.
- No custom software license has been asserted pending explicit author selection; third-party sources remain under their original upstream licenses.
