# FairU-GSL

Anonymous research artifact for **FairU-GSL: Fairness-Aware
Uncertainty-Guided Graph Structure Learning** (WSDM 2027).

## What the paper specifies

FairU-GSL is a transductive **binary** node-classification refinement. A GSL
backbone first produces a non-negative structure `S`, and an independent
three-member GCN ensemble produces a fixed predictive-entropy vector `U`.
FairU then changes edge weights between the backbone and the downstream GNN.
For `S[i,j]`, row `i` is the recipient and column `j` is the sender.

The sensitive attribute `G` is used only to form the cross-group indicator, the
fairness objective, and evaluation metrics. It is not a predictor feature.
The paper's main settings are `tau=2`, `beta=0.1`, `delta_eps=0.2`, and
`K=3`. S and U are frozen while the FairU stage learns the predictor,
recipient thresholds, and modulation strengths. Training uses SFS only on
same-group floor edges; inference is deterministic. Every refined matrix is
given self-loops and row-degree symmetric normalization
`D^(-1/2) (B + I) D^(-1/2)` without an extra symmetrization step.

The PDF does not contain a boxed, formal "Algorithm 1". The compact,
equation-derived pseudocode below is a transcription of Eqs. (1)--(15) and
the surrounding prose. The repository execution contract and unsupported
variants are stated in [`protocol/README.md`](protocol/README.md).

## Derived paper pseudocode

```text
Input: A, X (with G excluded), Y_D, G
Stage 1: learn S with a selected GSL backbone; train/finish the predictor.
Stage 2: freeze S and U; initialize epsilon and lambda.

for t = 1, ..., T:
    q_tilde = gate(exp(-U), epsilon - delta_eps * chi)
    q_train = q_tilde
    for same-group floor entries during training:
        q_train[i,j] = Bernoulli(beta)
    Ahat_train = S * q_train * phi(U, G, lambda)
    Abar_train = normalize_paper_adj(Ahat_train)
    logits = predictor_theta(X, Abar_train)
    loss = CE + alpha(t) * (alpha1*L_SP + alpha2*L_EO + alpha3*L_struct)
    update theta, epsilon, lambda only

At evaluation:
    disable SFS, form Ahat_fair with q_tilde, normalize, and predict.
```

## Reproduction status

The repository contains six adapter paths (`GRCN`, `PROGNN`, `PROSE`, `IDGL`,
`SLAPS`, and `SUBLIME`), documentation and loader specifications for the eight
paper datasets, protocol manifests, a validation-only tuning runner, and
provenance checks. A data-inclusive checkout may also carry the processed
dataset payloads; the default anonymous release is code-only until every
payload's redistribution rights are verified. The static artifact checks pass
without PyTorch. A GPU environment is required for training.

This snapshot does **not** claim that the manuscript's Table 2--6 numbers have
been regenerated. The manuscript does not publish the exact five seed IDs,
backbone-specific resolved configurations, FairU loss multipliers, sigmoid
curriculum constants, or stage-1 epoch budget. The repository records explicit
placeholders for those paper-unspecified values and refuses to call an
unresolved schedule an exact reproduction. Reference CSVs under `protocol/`
are never raw observations.

## Repository layout

```text
.
|-- train.py                         # six-backbone entry point
|-- src/                             # FairU equations, losses, metrics, loaders
|-- models/                          # GRCN, PROGNN, PROSE, IDGL, SLAPS, SUBLIME
|-- dataset/                         # schemas/provenance; payloads are optional
|-- configs/examples/                # smoke and paper-mode examples
|-- configs/search_spaces/           # validation-only prospective grids
|-- scripts/                         # validation, tuning, graph export, schedules
|-- protocol/                        # machine-readable table contracts
|-- results/README.md                # result schema and archival requirements
`-- artifacts/README.md              # reviewed experiment-bundle boundary
```

## Paper experiment map

Every research question, table, and figure of the manuscript (Tables 1--6,
Figures 1--6, RQ1--RQ8) maps to a checked-in entry point:

- Tables 1/2/5 and Figures 1--5 (main results, ablations, offset sweep, label
  ratio intervention): `scripts/run_paper.py` materializes the schedules and
  refuses unresolved cells; `scripts/tune.py` runs the validation-only tuning
  loop; `train.py` executes a frozen configuration (see "Paper-mode example").
- Table 3 (Wilcoxon/Holm significance): `scripts/analyze_table3.py` recomputes
  it from raw per-seed values (see [`protocol/README.md`](protocol/README.md)).
- Table 4 (FairGNN transfer): `scripts/export_graph.py` exports the frozen
  FairU structure `.npz` with a manifest and SHA-256 sidecar. External
  fair-GNN baselines are not redistributed; pin the official repository,
  license, command, and logs before comparing (see `table4_manifest.json`).
- Figure 6 (structural noise): `scripts/perturb_graph.py` applies seeded
  edge deletion/addition to the observed graph before training.
- Table 6 (efficiency): each run's result JSON carries an `efficiency` record
  with stage-wise mean epoch time and peak GPU memory (see
  [`results/README.md`](results/README.md)).

## Installation

Use Python 3.10 or newer. Install a PyTorch build compatible with the target
CPU/CUDA runtime first, then the direct dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the matching PyTorch wheel from https://pytorch.org/
python -m pip install -r requirements.txt
```

For the documented Linux target, see [`environment.yml`](environment.yml) and
[`requirements-lock.txt`](requirements-lock.txt). The lock is a target
environment, not evidence that the historical paper run used those exact
versions. Record `pip freeze`, CUDA/driver versions, GPU model, and the full
launch command with every archived result. DGL and PyTorch Geometric are not
needed by the six checked-in adapters; optional upstream components must be
recorded separately if used.

## Validate before running

These checks are dependency-free. In a data-inclusive checkout, run the full
integrity and schema audit:

```bash
python -B scripts/validate_artifact.py
python -B scripts/summarize_datasets.py --check
git diff --check
```

The code-only staging produced by `scripts/make_release.py` intentionally has
no dataset payloads. In that staging, use the release checker and skip the
payload-dependent checks:

```bash
python -B scripts/release_check.py --root .
python -B scripts/validate_artifact.py --skip-data
```

Run `summarize_datasets.py --check` only after the documented payloads have
been acquired and their checksums and provenance have been reviewed.

The validator checks Python syntax, configuration semantics, local Markdown
links, anonymous-release leaks, protocol matrix counts, numeric dataset
schemas, and every checked-in dataset checksum. To inspect a generated bundle:

```bash
python -B scripts/validate_artifact.py --scan-path artifacts/<bundle>
python -B scripts/release_check.py --root <extracted-upload-tree>
```

`release_check.py` is intended for an extracted upload tree. It rejects Git
metadata, caches, checkpoints, logs, credentials, absolute machine paths, and
incomplete protocol files.

## Datasets

The paper uses eight datasets and the repository records their manuscript Table
1 statistics and loader transformations. Payload files are present only in a
data-inclusive checkout whose redistribution rights have been verified:

| Dataset | Nodes | Table 1 features* | Table 1 `#Edges`* | Sensitive group | Label |
|---|---:|---:|---:|---|---|
| NBA | 403 | 95 | 10,822 | country | salary |
| BailA | 18,876 | 18 | 325,308 | WHITE | recidivism |
| CreditA | 30,000 | 13 | 1,136,858 | age group | next-month default |
| GermanA | 1,000 | 27 | 20,742 | gender | credit status |
| Pokec_n | 66,569 | 265 | 550,331 | region | working field |
| Pokec_z | 67,796 | 276 | 651,856 | region | working field |
| Syn-1 | 5,000 | 48 | 36,863 | synthetic group | synthetic class |
| Syn-2 | 5,000 | 48 | 47,449 | synthetic group | synthetic class |

`*` The paper's `#Feat` column describes the benchmark feature schema. The
loader removes the sensitive field before constructing predictor input, so the
actual predictor dimensions are 95, 17, 12, 26, 265, 276, 48, and 48 in the
same order. The paper's `#Edges` values use the compatibility convention
`floor((Observed nnz + N) / 2)`, where `Observed nnz` is loop-free and the
compatibility view has one explicit unit diagonal per node; they are not raw
relationship-row counts. [`dataset/README.md`](dataset/README.md) documents the
loader contract and column handling, and
`python -B scripts/summarize_datasets.py --json` reports the
raw-versus-predictor/adjacency figures for every dataset.

Relationship-file line counts are not edge counts. The loader maps IDs when
needed and makes the observed adjacency undirected and loop-free, yielding the
scientific observed matrix `A`. `add_self_loops(A)` is an explicit compatibility
helper for callers that need the historical looped representation. In
`paper_strict=true`, `train.py` passes loop-free `A` to every paper normalizer,
which adds the identity exactly once for each refined matrix. The audit script
reports raw rows, loop-free observed nonzeros, compatibility nonzeros, and the
Table 1 edge convention separately. NBA/Pokec nodes with label `-1` remain in
the transductive graph but are excluded from all splits.

Dataset redistribution is subject to upstream terms. Read
[`dataset/PROVENANCE.md`](dataset/PROVENANCE.md) before uploading payloads;
the local checksum manifest proves bytes, not licensing permission. A code-only
release retains this metadata and the loader code but omits the payloads.

## Smoke test

After installing PyTorch and acquiring the documented dataset payloads, run the
short CPU plumbing test:

```bash
python -B train.py --config configs/examples/smoke_grcn_germanA.json --device cpu
```

It checks loading, entropy estimation, the two-stage control path, FairU edge
operations, checkpoint selection, and JSON output. Its two-epoch metrics are
not paper results. The code-only staging cannot run this data-dependent test
until payloads are obtained under the provenance instructions. On a GPU,
replace `--device cpu` with `--device cuda:0` and keep the recorded
environment.

## Paper-mode example

[`configs/examples/grcn_germanA.json`](configs/examples/grcn_germanA.json) is a
fully explicit GRCN example using the paper's fixed FairU constants and the
repository's documented assumptions for values the manuscript omits. It
enables a 200-epoch backbone pretraining stage, freezes the learned structure
before the FairU stage, uses ordinary (unweighted) CE, and evaluates only
after validation checkpoint selection. The 200-epoch budget, seed schedule,
loss weights, and curriculum constants are assumptions; replace them only with
values supported by an archived validation record.

```bash
python -B train.py \
  --config configs/examples/grcn_germanA.json \
  --device cuda:0
```

For the vanilla UnGSL control, disable `use_sfs`, `use_phi`, and all FairU loss
weights and set `delta_eps=0`. Keep the same backbone, split, entropy cache,
epoch budget, and outer seeds when comparing the two methods.

## Validation-only tuning

Tune every backbone and FairU parameter on validation nodes only. The included
runner samples a declared grid, writes a manifest and append-only trial ledger,
forces `evaluate_test=false`, and freezes the winning parser-level
configuration. The offset-sensitivity grid is an ablation, not permission to
retune the main `delta_eps=0.2` value.

```bash
python -B scripts/tune.py \
  --base-config configs/examples/grcn_germanA.json \
  --search-space configs/search_spaces/fairu_grcn.json \
  --output-dir tuning_runs/grcn-germanA \
  --max-trials 24 \
  --search-seed 2027 \
  --tuning-runs 3 \
  --final-runs 5 \
  --device cuda:0
```

Review `tuning_runs/grcn-germanA/best_config.json`, scan the complete bundle,
then run that frozen file once with five final seeds. The final invocation must
include the tuning provenance hashes; a changed source tree, dataset, entropy
tensor, or scientific configuration is rejected.

The selection score is the paper rule
`(1 - ACC_val) + DeltaSP_val + DeltaEO_val` on the fractional scale. Ties use
higher validation AUC and then the earlier epoch. Report ACC, AUC, macro-F1,
Delta-SP, and Delta-EO on a 0--100 scale, with mean and population standard
deviation over the five outer seeds.

## Exact table release requirements

For the Table 4 transfer, export the selected frozen FairU structure with
`scripts/export_graph.py`.  The `.npz` payload is the raw, unnormalized
`Ahat_fair`; its manifest and SHA-256 sidecar bind it to the source tree,
dataset, config, checkpoint, entropy cache, and (for PROSE/IDGL) anchor IDs.
Anchor exports are rectangular `[N,R]`; square conversion is explicitly marked
as an approximation and must not be described as `N(B)`.

```bash
python -B scripts/export_graph.py \
  --config <resolved-config.json> --checkpoint <selected-checkpoint.pt> \
  --entropy <entropy-cache.pt> --output <graph.npz> \
  --representation auto
```

For each feasible Table 2 cell (43 of 48 cells), archive a one-to-one bundle
containing:

```text
resolved-config.json
launch-command.txt
validation-search-manifest.json
trial-ledger.jsonl
source-and-data-manifests.json
split-indices.npz and splits.sha256
entropy/<selected>.pt and entropy.sha256
environment-lock.txt and hardware.json
logs/<seed>.log
results/<seed>.json
```

The five OOM pairs in the manuscript are recorded in
`protocol/table2_manifest.json`. Table 3 must be recomputed from the raw five
seed values after averaging within each pair, then applying a two-sided
Wilcoxon signed-rank test and Holm correction across the five metrics. Never
recreate raw observations from published mean and standard deviation values.

Table 4 additionally requires pinned external Fair-GNN baseline repositories,
licenses, commands, and logs. Table 5 requires the exact ablation overrides
and the same two-stage protocol. `scripts/run_paper.py` materializes these
schedules but refuses to execute unresolved cells.

## Upload boundary

Upload source, configs, documentation, scripts, protocol manifests, and only
datasets whose redistribution rights are documented. Exclude `.git`,
`__pycache__`, `.venv`, `entropy/`, `tuning_runs/`, generated `results/*`,
unreviewed `artifacts/*`, checkpoints, logs, local archives, SSH credentials,
author names, email addresses, and absolute machine paths. Run
`scripts/release_check.py` on the extracted tree and then repeat
`scripts/validate_artifact.py` after cloning the anonymous URL.

To build the recommended code-only tree from this checkout, choose a new
sibling directory and run:

```bash
python -B scripts/make_release.py --output ../FairU-GSL-anonymous-release
```

The command copies only reviewed source and metadata. It refuses
`--include-data` while `dataset/PROVENANCE.md` contains unresolved fields.

The release is a reproducibility aid, not a fairness guarantee. Sensitive
attributes require lawful handling and data minimization; lower aggregate SP or
EO gaps do not establish individual, intersectional, or causal fairness.
