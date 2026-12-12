# Paper Protocol Files

This directory records the experimental contracts implied by the DASFAA 2027 manuscript. It is separate from executable training configs so a published number cannot silently become a default.

The manuscript contains a formal **Algorithm 1**. The execution summary in the repository [`README.md`](../README.md) mirrors that algorithm and Eqs. (1)--(15). The machine-readable manifests below distinguish values printed in the paper from values that must be supplied by a new validation record.

## Table 2

`table2_manifest.json` enumerates six backbones x eight datasets (48 cells), with the five cells marked OOM in the manuscript and 43 feasible pairs. `table2_reference.csv` stores the printed mean and standard deviation only; it is reference material, not raw observations. The paper reports five outer seeds but does not identify them. The repository's `42 + 1000 * run` schedule is therefore an explicit placeholder, not a recovered historical schedule.

The paper-fixed FairU values are:

```text
tau = 2
beta = 0.1
delta_eps = 0.2 (one shared cross-group offset)
K = 3 entropy members
SFS = enabled during training, deterministic floor at inference
phi = enabled
```

The paper also requires frozen `S` and `U` during the FairU stage, but does not print the stage-1 epoch budget, loss multipliers, sigmoid `kappa`/`t0`, seed IDs, or complete backbone search spaces. `table2_manifest.json` records the repository assumptions for these fields and marks them unresolved until a validation-only search artifact is attached.

## Tuning and final evaluation

Tune backbone and FairU values on validation nodes only. Use the same split, entropy cache, stage budgets, and seed schedule for paired UnGSL and FairU-GSL runs. Select the epoch by:

```text
s_val = (1 - ACC_val) + DeltaSP_val + DeltaEO_val
```

The three terms are fractions in the selection calculation. Ties use higher validation AUC, then the earlier epoch. Enable test evaluation only after the configuration is frozen. Report the five final seeds as mean plus population standard deviation on the 0--100 percentage-point scale.

Use `scripts/tune.py` to create a validation-only manifest and ledger, then review `best_config.json`. Use `scripts/run_paper.py` to materialize a Table 2 or Table 5 schedule. It refuses to execute a cell until a resolved config and same-stem `.provenance.json` sidecar are present.

```bash
python -B scripts/run_paper.py --table table2 --method FairU-GSL --dry-run
python -B scripts/run_paper.py --table table5 --variant Full --dry-run
```

## Table 3 and Section 6.4

**Table 3 is the controlled UnGSL-`beta*` comparison on GRCN.** The printed grid is `{0.01,0.05,0.1,0.2,0.4,0.6,0.8,0.95}` on CreditA, GermanA, and Syn-2. The strict `ungsl_beta_sensitivity` variant keeps `delta_eps=0`, SFS disabled, `phi` disabled, and all FairU loss weights at zero. For example, the GermanA validation-only search is materialized with:

```bash
python -B scripts/tune.py \
  --base-config configs/examples/grcn_germanA_beta_sensitivity.json \
  --search-space configs/search_spaces/ungsl_grcn_beta_sensitivity.json \
  --output-dir tuning_runs/ungsl-beta-germanA \
  --max-trials 8 --tuning-runs 5 --final-runs 5 --device cuda:0 --dry-run
```

Remove `--dry-run` only for an intended validation run. The tuner minimizes the mean validation `100-ACC+DeltaSP+DeltaEO` score, with higher validation AUC and then lower trial index as implementation tie-breaks. The selected `beta*` is not retuned on test data. Change the base dataset to CreditA or Syn-2 for the other two printed cells. Historical validation curves are not present and must not be reconstructed from Table 3 mean/std values.

**Section 6.4 contains the Wilcoxon/Holm analysis.** To recompute it, provide one real raw row per dataset/backbone pair, method, metric, and seed in a copy of `table3_input_template.csv`, then run:

```bash
python -B scripts/analyze_table3.py \
  --input protocol/table3_raw.csv \
  --output protocol/section6_4_computed.json \
  --pair-output protocol/section6_4_pair_changes.csv \
  --expected protocol/table3_expected.json
```

The script first requires matched five-seed schedules and averages those seeds within each pair, then performs a two-sided Wilcoxon signed-rank test across 43 feasible pairs. It applies Holm correction across the five metrics and rejects partial input by default. Seedless pair means may be analyzed only as explicitly marked preaggregated input; they do not verify the five-seed protocol. Do not fabricate seed rows from a mean and standard deviation.

## Table 4 and Table 5

`table4_manifest.json` describes the FairGNN transfer comparison. External baseline repositories are not redistributed here; every external row needs a pinned URL/commit, license, environment lock, command, log, and result file. `table5_manifest.json` describes the GRCN ablations and their explicit overrides. Both tables use the same validation selection rule, five-run reporting convention, and two-stage frozen-structure contract as Table 2.

To create the graph input for Table 4, first save the selected model state and the exact entropy/anchor artifacts, then run:

```bash
python -B scripts/export_graph.py \
  --config <resolved-config.json> --checkpoint <selected-checkpoint.pt> \
  --entropy <entropy-cache.pt> --output <graph.npz> \
  --representation auto
```

The archive stores raw `Ahat_fair` and is accompanied by a manifest and a SHA-256 sidecar. It is not normalized and does not contain a prediction self-loop. Strict export requires the post-FairU square matrix and forbids `--representation anchor` and `--allow-derived-anchors`. For native PROSE or scalable-IDGL anchors `R`, the exact induced square operator is `row_norm(R) @ col_norm(R).T`; FairU is applied after that expansion, not to `R` itself. An explicit `paper_square_max_nodes` bound fails fast rather than silently changing the scientific path. Non-strict rectangular compatibility exports are labeled separately and are not strict Table 4 evidence.

## Sensitivity, label ratios, noise, and efficiency

Section 6.9 varies `delta_eps` over `{0,0.1,0.2,0.3,0.5,0.8}` with GRCN on CreditA and Syn-2. `configs/examples/grcn_creditA_offset_sensitivity.json` and `configs/search_spaces/fairu_grcn_offset_sensitivity.json` declare this as an ablation; it does not retune the main method's fixed `delta_eps=0.2` per dataset.

Section 6.10 uses GRCN on CreditA and Syn-2 with label ratios `{0.8,0.6,0.4,0.2}`. Each run computes or reuses the ordinary 100%-label K=3 entropy cache to select the higher-mean-entropy group `h`, then reduces labels only within `h`. Group `ell`, validation, and test indices remain unchanged, and each reduced split gets its own retrained entropy cache. The per-class without-replacement sampler and `minority_ratio_seed=42` are explicit implementation assumptions, not manuscript facts. That seed is independent of the outer training seeds so all five runs share the same reduced split. The result records the reference/reduced cache hashes, split digests, retained and dropped indices, and actual ratio.

Section 6.11 uses NBA with paired deletion/addition at 0/20/40/60/80 percent; `scripts/perturb_graph.py` writes the noisy graph and its provenance. Section 6.12 uses the synchronized stage-wise timing and peak-memory records described in [`results/README.md`](../results/README.md). Neither the historical offset curves, label-ratio curves, noise curves, nor efficiency raw records are reconstructed by these protocols.

## Cell archive contract

For each feasible cell, keep the following together:

```text
resolved_config.json
launch_command.txt
validation_search_manifest.json
trial_ledger.jsonl
source_and_data_manifests.json
split_indices.npz and splits.sha256
entropy/<selected>.pt and entropy.sha256
environment_lock.txt and hardware.json
logs/<seed>.log
results/<seed>.json
```

The `protocol/` reference files do not satisfy this archive contract by themselves. A clean static validation means that the schedule and schema are well formed; it does not mean that the manuscript's numerical tables have been reproduced.
