# 13 · Engineering, resource limits and reproducibility

Feasibility on an 8 GB consumer GPU is a *method* constraint here: it is why the fitness sample is staged, why
the test evaluation streams, and why the database is 3.95 GB rather than 16.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| I01 | Hardware envelope | One RTX 4060, 8,188 MiB, 32 GB RAM; peak search VRAM 5.73 GB, build 3.95 GB | Keep; every cost estimate in the thesis is measured on this machine and must say so | **ENG** | `outputs/runtime/profile_10gen.json`; `validation_experiments_audit` §II | Decided | The whole feasibility argument |
| I02 | Memory strategy | Streamed test KL/PPL per batch (no full log-prob cache); fp16 CPU cache for 8 K fitness; **streamed** dense reference in 16,384-token chunks for 32 K/64 K stages; covariance accumulated on CPU with a reused GPU scratch set; `cov_chunk_layers` | Keep | **ENG** | `sampling audit` §5: cache 2.49 / 9.96 / 19.91 GB at 8 K / 32 K / 64 K; 131,072-token fitness would need 39.83 GB and is **not** a candidate. The 1.5B build would have OOMed with the original GPU-side Gram matrices (`multimodel_hardlock_audit` §6.1) | Decided | Which schedules are affordable (E14) |
| I03 | Framework | PyTorch 2.15 + Transformers 5.23, Python 3.14; numpy/safetensors only otherwise | Keep, and record versions in every JSON | **ENG** | `evaluate.py:versions()` writes them | Decided | — |
| I04 | Database generation | Offline CLI (`python -m evohybrid.database build/annotate/info`), atomic per-block files, resumable only on a matching `build_hash` | Keep | **ENG** | C74/C75 | Decided | — |
| I05 | Module separation | `contract` (geometry/accounting), `config` (schema/validation), `adapters` (per-architecture), `database` (candidates), `algorithm` (search), `baselines`, `experiments`, `evaluate`, `benchmark`, `staged_run` | Keep | **OWN** | `deviation_map` #1; this is what makes "no hidden global state in notebooks" true (`AGENTS.md` rule 6) | Decided | — |
| I06 | Per-run record | JSON with config, `build_hash`/`search_hash`/`eval_hash`, seed, band, realised MACs, per-block allocation, history, timings, versions, `allocation_repairs` | Keep; add the fitness schedule and the split indices to the production runner (currently only `staged_run.py` writes block indices) | **OWN-E** | Better than what DarwinLM/EvoPress report (`methodology_audit` §A.4) | Decided | Reproducibility claim |
| I07 | Profiling | Profile database build, covariance collection, search and inference separately | Keep | **ENG** | `profile_10gen.json`; `probe_17_runtime_scaling.py` | Decided | The cost model in every feasibility statement |
| I08 | Test inventory | 64 fast pass / 16 skipped; 80 pass with `EVOHYBRID_SLOW=1` | Keep, and make the slow suite mandatory before any grid launch | **OWN-E** | `d1_tolerance_investigation` §7; `multimodel_hardlock_audit` §6.3 (71 passed at that time; the suite has grown) | Decided | — |
| I09 | Determinism | Seeded RNG streams; two consecutive builds byte-identical; a probe re-run reproduced every value bit-for-bit | Keep; state that bf16 GPU kernels are *not* guaranteed bitwise across hardware, only the build is | **OWN-E** | `probe_10_build_reproducibility`, `probe_11_cov_device_ab`; `validation_experiments_audit` §VII | Decided | — |
| I10 | Identity model | Three hashes: `build_hash` (geometry + ladder + calibration + operators), `search_hash` (search config), `eval_hash` (evaluation config); every run record also carries `provenance` — git commit, branch, dirty flag and a hash of the uncommitted diff (`evohybrid.provenance`, 2026-12-14) | Keep; every table in the thesis must name the hashes that produced it | **OWN-E** | `HANDOFF` §Regeneration; the C1 fix and the geometry refactor each invalidated a whole database | Decided | Artefact lineage |
| I11 | Peak-resource statement | Report peak VRAM/RAM per phase | Keep; the 40 % check must be run before that budget is promised | **ENG** | `methodology_audit` §F.4: 64 K fitness doubles the transient logits and the cache | Decided | — |
| I12 | Disk budget | `max_disk_gb` 5 (0.5B) / 24 (1.5B); probe database 3.95 GB | Keep; a 5 % ladder (6.32 GB at 0.5B) breaches the guard by design, which is one reason it is not primary | **ENG** | `ladder_granularity_audit` §1.2 | Decided | Which ladder is buildable |
| I13 | Known operational pitfall | A killed background run leaves an orphaned python holding VRAM/RAM and makes every later timing 4–5× slow | Record it in the repo docs (this row is the record) | **ENG** | `validation_experiments_audit` §6.1 diagnostic note: three timing attempts were discarded for exactly this reason; under WDDM the card stayed at 100 % | Decided | Any future timing measurement |
| I14 | What is *not* automated | No CI, no container, no W&B; reproduction is "run these commands on this machine" | Accept for the thesis; state it in the reproducibility section | **ENG** | The thesis' claim is reproducibility of *results given the artefacts*, not of the environment | Decided | — |

## Cost model currently on the table (measured, this machine)

| Phase | Cost | Source |
|---|---|---|
| Database build, probe ladder | 455 s / 3.951 GB (pre-C1); 988 s build + 285 s block-error measurement (post-C1) | `HANDOFF`; `methodology_audit` §K.1 |
| Covariance collection | 4.81 s (128 windows, 3 layers) → 9.28 s (256) → 18.5 s (512) | probe 19 |
| Fitness eval, 8,192 tok | 0.64–0.66 s standalone; 0.97–1.25 s inside the search loop | probe 17; profile; 6.1 smoke |
| Fitness eval, 32,768 tok | 2.72 s standalone; 7.4 s streamed in-loop | probe 17; 6.1 |
| Fitness eval, 65,536 tok | 5.65 s standalone; 15.0 s streamed in-loop | probe 17; 6.1 |
| 200-generation run, flat 8 K | ≈0.9 h | 6.1 smoke |
| 200-generation run, staged | ≈3.4 h | 6.1 smoke |
| Full 45-run grid, flat 8 K | **21.1 h** for the 36 searching runs; 26.4 h if the 9 static arms are also charged a full search | probe 17; `seeds_and_reproducibility_audit_2026-12-13` §6 |
| Full 45-run grid, staged (64 K final) | **111 h** for the 36 searching runs, from the measured 3.08 h/run (`f61_staged_t020_s0.json`, 2026-12-14); the 56.7 h probe-17 projection is superseded | §6.1; probe 17 |
| Full 45-run grid, flat 64 K | 226.7 h (9.4 d) — not affordable | probe 17 |
| Whole-stream 2,048-token test, per config | ≈1 min | `sampling audit` §5 |

**The one number to re-derive before the grid:** the earlier "144–240 h" estimate appears in older documents and
includes rebuilds and retries; the executable grid's search cost is 21.1–56.7 h depending on the schedule for
its 36 searching runs (26.4–70.8 h if the 9 static arms are charged a full search, which they are not — they
run once). A 3× discrepancy in a feasibility claim is the kind of thing a panel notices (`methodology_audit`
§F.2); so is a run count that disagrees with the runner (`seeds_and_reproducibility_audit_2026-12-13` S2).

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | I09/I10 recorded after the geometry refactor | `multimodel_hardlock_audit` §6.3 |
| 2026-12-12 | I13 added; cost model consolidated from probes 17 and the 6.1 smoke runs | `validation_experiments_audit` §6.1 |
| 2026-12-13 | Grid restated 42 → **45 runs** and re-costed per arm: 21.1 h flat 8 K / 56.7 h staged for the 36 searching runs (the old table charged the 9 static arms a full 3,201-evaluation search, which they do not run) | `seeds_and_reproducibility_audit_2026-12-13` §6; `experiments.py:22-23,54,76` **[code]** |
| 2026-12-14 | **I10 extended with code provenance**: every run record carries `provenance` (commit, branch, dirty flag, worktree diff hash), because a behavioural fix changes results without changing a config hash; the build manifest carries the same block | `src/evohybrid/provenance.py`; `tests/test_alignment_remediation.py` |
