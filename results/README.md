# Result Files

Training writes one JSON document per invocation to:

```text
results/<backbone>/<dataset>/<run-id>.json
```

The default run ID combines a microsecond-resolution UTC timestamp with a 12-character configuration-hash prefix. Set `run_name` only when an intentional stable filename is needed. The nested layout separates datasets and backbones, and the writer refuses to overwrite any existing path.

Schema version 2 contains:

- `schema_version`: result schema revision.
- `metadata`: UTC creation time, runtime, environment, run seeds, device, deterministic-mode request, evaluation split, full configuration SHA-256 and filename prefix, stable scientific-configuration SHA-256, plus an explicit configuration-scope note.
- `config`: effective parser defaults plus supplied JSON/CLI scientific keys after CLI overrides. Output and machine-path keys, disabled legacy keys, and inactive defaults owned by another backbone are excluded. Backbone-internal `conf.get` defaults are not expanded, so this is not yet a fully resolved configuration.
- `provenance.config_input`: SHA-256 and byte count of the exact JSON bytes loaded through `--config` (or `null` for a CLI-only run).
- `provenance.source`: aggregate and per-file SHA-256 values for `train.py`, `requirements.txt`, and Python files under `src/`, `models/`, and `scripts/`.
- `provenance.dataset`: aggregate and per-file SHA-256 values for the actual files read from the selected dataset directory.
- `runs`: one metric object per training seed. Every run includes a 1-based `selected_epoch`, an `entropy` record with separate tensor-content and serialized cache-file hashes, and a nested `selection` object with validation metrics, objective name, direction, and value. Section 6.10 runs additionally include `label_ratio` with the fixed 100%-label reference group/hash, the reduced entropy cache identity, fixed subsampling seed, split digests, and retained/dropped indices. The `execution_branch` object records the instantiated backbone, refinement class, and dense/anchor/fallback structure path. An `efficiency` object records the stage-1 and stage-2 epoch counts and mean per-epoch wall time in seconds, plus `peak_gpu_memory_mib` from `torch.cuda.max_memory_allocated` (null on CPU-only runs) and the device string; these fields support the manuscript's Section 6.12 efficiency comparison. A final run's top-level ACC/AUC/F1/SP/EO values are test metrics; a tuning run's values are validation metrics.
- `summary`: population mean and standard deviation for ACC, AUC, macro-F1, delta-SP, and delta-EO.

During tuning, `evaluate_test=false` makes every run return validation metrics and records `metadata.evaluation_split` as `validation`. Final reporting must use a reviewed `best_config.json` with `evaluate_test=true`. Because internal backbone defaults are not expanded automatically, archival configurations must state those values explicitly.

`results/` is ignored except for this guide. It is a scratch execution area, not the publication archive. After reviewing a final result and its associated search records, logs, split manifest, and environment lock, place the complete path-scanned bundle under [`artifacts/`](../artifacts/README.md).
