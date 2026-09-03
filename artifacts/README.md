# Frozen Experiment Bundles

This directory is the version-controlled destination for reviewed benchmark
records. It intentionally contains no claimed paper result in the current
snapshot.

Use `tuning_runs/` and `results/` for scratch execution; both are ignored by
Git. For a result that will be cited or compared with a manuscript table, place
one self-contained, immutable bundle under:

```text
artifacts/<experiment-id>/
```

The bundle should contain the exact command, search manifest, append-only trial
events, winning resolved configuration, raw per-seed result JSON, stdout/stderr,
environment lock and hardware metadata, split-index manifest, and SHA-256 files
described in the [repository README](../README.md). Include the
selected entropy cache tensor itself unless byte-identical regeneration has been
verified in the locked deterministic environment.

Before committing a bundle, run:

```bash
python -B scripts/validate_artifact.py --scan-path artifacts/<experiment-id>
```

Do not place a hand-edited summary here without the linked raw records. Copying
a bundle into this directory does not itself establish paper reproduction; its
configuration, source/data hashes, environment, and expected metrics still need
independent review.
