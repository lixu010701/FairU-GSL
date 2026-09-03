# Paper Protocol Files

This directory records the experimental contracts implied by the WSDM 2027
manuscript. It is separate from executable training configs so a published
number cannot silently become a default.

The PDF does not contain a boxed, formal "Algorithm 1". The algorithmic
pseudocode in the repository [`README.md`](../README.md) ("Derived paper
pseudocode") is a derived transcription of Eqs. (1)--(15)
and the surrounding prose. The machine-readable manifests below likewise
distinguish values printed in the paper from values that must be supplied by a
new validation record.

## Table 2

`table2_manifest.json` enumerates six backbones x eight datasets (48 cells),
with the five cells marked OOM in the manuscript and 43 feasible pairs.
`table2_reference.csv` stores the printed mean and standard deviation only; it
is reference material, not raw observations. The paper reports five outer
seeds but does not identify them. The repository's `42 + 1000 * run` schedule
is therefore an explicit placeholder, not a recovered historical schedule.

The paper-fixed FairU values are:

```text
tau = 2
beta = 0.1
delta_eps = 0.2 (one shared cross-group offset)
K = 3 entropy members
SFS = enabled during training, deterministic floor at inference
phi = enabled
```

The paper also requires frozen `S` and `U` during the FairU stage, but does not
print the stage-1 epoch budget, loss multipliers, sigmoid `kappa`/`t0`, seed
IDs, or complete backbone search spaces. `table2_manifest.json` records the
repository assumptions for these fields and marks them unresolved until a
validation-only search artifact is attached.

## Tuning and final evaluation

Tune backbone and FairU values on validation nodes only. Use the same split,
entropy cache, stage budgets, and seed schedule for paired UnGSL and FairU-GSL
runs. Select the epoch by:

```text
s_val = (1 - ACC_val) + DeltaSP_val + DeltaEO_val
```

The three terms are fractions in the selection calculation. Ties use higher
validation AUC, then the earlier epoch. Enable test evaluation only after the
configuration is frozen. Report the five final seeds as mean plus population
standard deviation on the 0--100 percentage-point scale.

Use `scripts/tune.py` to create a validation-only manifest and ledger, then
review `best_config.json`. Use `scripts/run_paper.py` to materialize a Table 2
or Table 5 schedule. It refuses to execute a cell until a resolved config and
same-stem `.provenance.json` sidecar are present.

```bash
python -B scripts/run_paper.py --table table2 --method FairU-GSL --dry-run
python -B scripts/run_paper.py --table table5 --variant Full --dry-run
```

## Table 3

`table3_expected.json` stores the printed Wilcoxon/Holm summary. To recompute
it, provide one raw row per dataset/backbone pair, method, metric, and seed in
a copy of `table3_input_template.csv`, then run:

```bash
python -B scripts/analyze_table3.py \
  --input protocol/table3_raw.csv \
  --output protocol/table3_computed.json \
  --pair-output protocol/table3_pair_changes.csv \
  --expected protocol/table3_expected.json
```

The script first averages the five seeds within each pair, then performs a
two-sided Wilcoxon signed-rank test across the 43 feasible pairs. It applies
Holm correction across the five metrics and rejects partial input by default.
Do not fabricate seed rows from a mean and standard deviation.

## Table 4 and Table 5

`table4_manifest.json` describes the FairGNN transfer comparison. External
baseline repositories are not redistributed here; every external row needs a
pinned URL/commit, license, environment lock, command, log, and result file.
`table5_manifest.json` describes the GRCN ablations and their explicit
overrides. Both tables use the same validation selection rule, five-run
reporting convention, and two-stage frozen-structure contract as Table 2.

To create the graph input for Table 4, first save the selected model state and
the exact entropy/anchor artifacts, then run:

```bash
python -B scripts/export_graph.py \
  --config <resolved-config.json> --checkpoint <selected-checkpoint.pt> \
  --entropy <entropy-cache.pt> --output <graph.npz> \
  --representation auto
```

The archive stores raw `Ahat_fair` and is accompanied by a manifest and a
SHA-256 sidecar.  It is not normalized and does not contain a prediction
self-loop.  For PROSE or scalable IDGL, preserve the native rectangular
`[N,R]` anchor representation with `--representation anchor` and provide the
exact `--anchor-indices` file.  Converting it to a square graph uses the
documented two-sided anchor expansion and is explicitly an approximation, not
`N(B)`; the manifest records this distinction.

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

The `protocol/` reference files do not satisfy this archive contract by
themselves. A clean static validation means that the schedule and schema are
well formed; it does not mean that the manuscript's numerical tables have been
reproduced.
