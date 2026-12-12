# 07 · Candidate database, local proxy and rebuild policy

The database is the artefact both arms share. Its integrity is what makes the comparison an experiment
rather than a demonstration. Implementation: `src/evohybrid/database.py`, `adapters/base.py`.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| C09 | Candidate generation | Offline, training-free, before any search | Keep | **LIT-B** | DarwinLM §3.2 "Level Database Generation" builds a level database offline; EvoPress likewise. Ours extends it across two operators, which is the composition | Decided | The 455–988 s build, the 3.95 GB payload, the hashes |
| C10 | Candidate metadata | Per entry: operator, rung, kept indices, stored payload, realised MACs, analytic local error, and (since the fix) executed block-output error | Keep; make `proxy_error_block` a required field for every non-dense entry | **OWN-E** | `database.info` prints both tables; all 960 non-dense candidates carry `proxy_error_block` (`methodology_audit` §K.1) | Decided | Any local-vs-global analysis becomes invalid without the executed number (see C72) |
| C71 | Covariance spaces | Four: `layer_input` (q input), `mlp_input` (post-attention norm output, feeds gate/up), `o_input` (attention output, feeds o), `intermediate` (feeds down) | Keep, and state in Ch. 3 that these are **four different 896/4864-wide spaces with different scales** (`tr H` = 11.30 / 368.11 / 0.23 / 51.15 at L00) | **OWN-E** | C1's diagnosis: a dimension check cannot catch a wrong space because the widths coincide at 896. Four spaces plus the space-identity test is the fix (`tests/test_covariance_space.py`) | Decided | The whole MLP-SVD arm |
| C72 | Local error definition | Two numbers: the analytic `H`-weighted relative error of the matrix whose output is used, and `proxy_error_block` = executed `‖y_cand − y_dense‖/‖y_dense‖` on `diag` | Keep both, labelled: "analytic per-matrix residual" and "executed block-output error". Never call the analytic one a block error | **OWN-E** | The analytic form summed **non-functional** errors for `gate`/`up`/`q` (their outputs are not computed after coupled removal), over-penalising pruning and explaining the "proxy prefers SVD" finding. Measured: attention rung 1 analytic ranks SVD 5.5× better (0.0061 vs 0.0334) while the executed error ranks **prune 30 % better** (0.070 vs 0.100) (`methodology_audit` §H1, §K.3) | Decided | The initialisation prior and the A04 local-vs-global ablation |
| C73 | Operator prior | `_best_op` reads `proxy_error_block` when present, else the analytic proxy; used by the `proxy` init and the uniform arm's operator rule | Keep the fallback, but the *default* init is now `random` (E10), so the prior no longer steers the search | **OWN-E** | `tests/test_block_error_proxy.py::test_best_op_*`; the old default started the hybrid at KL 2.865 vs 0.567 for a fixed-rule start, i.e. the prior was actively harmful (`methodology_audit` §H3) | Decided | — |
| C74 | Storage layout | One atomic file per block + manifest; bf16 payload; SVD factors stored once and sliced per rung | Keep | **ENG** | Atomic writes prevent a half-built database from being read; factor-once-sliced is what makes 8 rungs affordable on disk (`ladder_granularity_audit` §1.2 note) | Decided | Disk and build time |
| C75 | Build identity | `build_hash` covers geometry (`model.dims`), ladder, calibration split and operators; `--resume` only continues a matching hash | Keep. Any ladder/geometry/calibration change is a **rebuild**, and every number measured against the old hash is dead | **OWN-E** | The geometry change alone invalidated the pre-refactor database; the C1 fix invalidated the previous one (`build_hash 9a4d0c9e…` → `5f62dc21…`) | Decided | Artefact lineage; the thesis must state which hash produced which table |
| C76 | Switch table | Per `(block_type, rung)`: prune and SVD actual MACs, delta, `pairing_ok` against the *model's* block size | Keep | **OWN-E** | The 1.5B audit showed the denominator was hardcoded to 0.5B and silently disabled every MLP operator switch once entry MACs were corrected (`multimodel_hardlock_audit` §2.5). `test_switch_table_pairing` now checks against `db.dims` | Decided | The operator bit's availability per rung |
| C77 | Executed-error measurement protocol | One block compressed at a time, dense prefix, real HF forward, `diag` split (16 × 512 = 8,192 tokens), bf16 | Keep; state it as a **local** diagnostic with an 8 K-token caveat | **OWN-E + ENG** | `database.measure_block_errors`, 285 s for 960 candidates. It says nothing about inter-block interaction and is not a substitute for model KL (`methodology_audit` §K.4) | Decided | Reading it as an additive objective would repeat EvoPress's target mistake |
| C78 | Level 0 | Dense by absence — no stored copy | Keep | **ENG** | Saves 48 × a block's dense payload; the dense path is the ordinary HF forward | Decided | — |
| C79 | Additivity assumption | **Not** assumed anywhere in the search; only used in the audits' arithmetic when estimating a move's KL effect | Keep the prohibition; state it once | **OWN** | EvoPress and OPTISHEAR both argue the compression error is *not* additive; the ladder audit uses additivity only to say a 75× finer SVD grid is not resolvable, never as a result (`ladder_granularity_audit` §6) | Decided | A DP baseline (B09) that *does* assume additivity is legitimate precisely because it is a baseline, and EvoPress's central point is that it fails |

## Database facts used by other sections

| Fact | Value | Source |
|---|---|---|
| Blocks | 48 (24 attention q+o, 24 MLP gate+up+down) | `deviation_map` #5 |
| Candidates (probe ladder) | 960 non-dense entries, all with executed block error | `methodology_audit` §K.1 |
| Build cost | 455 s / 3.951 GB (old); 988 s build + 285 s error measurement (post-C1) | `HANDOFF`; `methodology_audit` §K.1 |
| Predicted storage, recommended ladder | 3.79 GB (0.5B, 7 steps); 13.36 GB (1.5B, 7 steps) | `ladder_granularity_audit` §1.2 |
| Preview of the operator map | attention rung 1: prune 0.0108 vs SVD 0.0107; rung 4: 0.409 vs 0.025; MLP rung 1: 0.157 vs 0.621 | `outputs/results/operator_ladder_sweep.csv` |

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | C71/C72 landed; database rebuilt as `5f62dc21…` | `methodology_audit` §K.1 |
| 2026-12-12 | C73's role reduced (random init became the default); C79 made explicit | `HANDOFF` §Open 3; `ladder_granularity_audit` §6 |
