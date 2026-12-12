# Dataset Provenance and Redistribution Record

The files in this directory are processed benchmark payloads. A local SHA-256 hash proves only that a copy has the same bytes; it does not grant a right to redistribute those bytes. This record separates what is known from what still has to be verified before an anonymous release.

## Source pointers

The paper identifies the datasets through the following public references:

| Dataset(s) | Public source or citation pointer | What is verified here | What must still be verified |
|---|---|---|---|
| NBA, Pokec_n, Pokec_z | [PyGDebias repository](https://github.com/yushundong/PyGDebias), cited as Dong et al., WWW Companion 2024 | The pointer is public and is the source family named in the paper | Exact download URL/file, upstream commit or release, retrieval date, license, redistribution terms, upstream checksum |
| BailA, CreditA, GermanA, Syn-1, Syn-2 | [FairGraphBench paper](https://arxiv.org/abs/2407.12112), [published DOI](https://doi.org/10.1145/3637528.3671616), [official repository](https://github.com/XweiQ/Benchmark-GraphFairness) | The benchmark family and citation match the paper | Dataset host/download URL, exact version, retrieval date, license for each payload, redistribution terms, upstream checksum |

Do not infer a dataset license from the paper's license or from the license of a code repository. If a source permits download but not redistribution of processed bytes, the anonymous repository must omit that payload and provide a downloader/preprocessor with the upstream checksum instead.

## Payload manifest to complete

Fill every `PENDING` field from the original source and retain the evidence in the private experiment record. The local `dataset/checksums.sha256` values are the **artifact checksum** column; they are generated from the bytes currently checked in and are not upstream checksums.

| Dataset | Checked-in files | Artifact checksum | Original URL/file | Upstream version/commit | Retrieved (UTC) | License | Redistribution permission | Upstream checksum | Preprocessor |
|---|---|---|---|---|---|---|---|---|---|
| NBA | `nba.csv`, `nba_relationship.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| BailA | `bailA.csv`, `bailA_edges.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| CreditA | `creditA.csv`, `creditA_edges.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| GermanA | `germanA.csv`, `germanA_edges.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Pokec_n | `region_job_2.csv`, `region_job_2_relationship.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Pokec_z | `region_job.csv`, `region_job_relationship.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Syn-1 | `syn1_feat.csv`, `syn1_edges.txt`, `syn1_label.txt`, `syn1_sens.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Syn-2 | `syn2_feat.csv`, `syn2_edges.txt`, `syn2_label.txt`, `syn2_sens.txt` | see `checksums.sha256` | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

The manifest is intentionally explicit about pending fields. Replacing `PENDING` with an inferred URL or a guessed license would make the release less auditable, not more complete.

## Reconstructing the checked-in representation

The canonical loader is `src/fairness_utils.py`; the dependency-free audit in `scripts/summarize_datasets.py` mirrors its schema logic. For each dataset, archive the exact source files and command/script used for these operations:

1. Parse the source table and relationship file; map external node IDs to row indices where applicable.
2. Encode the binary label and sensitive attribute using the per-dataset mappings implemented in `src/fairness_utils.py`.
3. Remove the target, identifier/administrative fields, and the sensitive field from predictor features `X`. Keep `G` as a separate vector.
4. Remove invalid relationship rows and make the observed adjacency undirected and loop-free. If a compatibility representation is needed, apply `add_self_loops(A)` explicitly, or let the paper normalizer add the identity once while constructing `N(B)`.
5. Apply the fixed split procedure with loader seed `20`; export the resulting train/validation/test index arrays for every archival run.
6. Record the post-processing node count, predictor feature count, edge count, label/group counts, and SHA-256 of every input and output file.

The current manuscript's Table 1 `#Feat` is the predictor dimension after step 3, not the raw CSV schema width before exclusions. For `NBA, BailA, CreditA, GermanA, Pokec_n, Pokec_z, Syn-1, Syn-2`, these dimensions are `95, 17, 12, 26, 265, 276, 48, 48`. In particular, the sensitive column is not part of `X`; regenerated statistics and documentation must use this same post-exclusion convention.

## Release decision

Before uploading `dataset/`, a reviewer should be able to answer all of these questions for every payload:

- Which exact upstream bytes produced it?
- Which preprocessing code and parameters produced the checked-in bytes?
- Which license governs the source and the processed derivative?
- Is anonymous redistribution explicitly permitted?
- Can the artifact checksum and upstream checksum both be verified?

If any answer is unknown, omit that payload from the public archive and publish the verified acquisition/preprocessing instructions instead. The repository's static validators will check local integrity and schema consistency, but they cannot establish legal provenance.
