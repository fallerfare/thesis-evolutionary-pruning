# 10 · Evaluation protocol

Implementation: `evaluate.py` (streamed test KL + PPL), `benchmark.py` (runtime), `adapters/qwen.KLFitness`
(fitness). Data sizes and splits are in [09](09_DATA_SPLITS_AND_SAMPLING.md); arm definitions and statistics
in [11](11_BASELINES_AND_STATISTICS.md).

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| V01 | Primary quality metric | Held-out KL divergence to the dense model | Keep | **LIT-A** | EvoPress measures KL "between the two models" as its degradation measure; OPTISHEAR argues for a global divergence over local reconstruction. KL is the right primary because it is the quantity the search optimises and it is defined against a reference a reader can reproduce | Decided | — |
| V02 | Secondary metric | WikiText-2 perplexity on the same windows | Keep, **with the context stated in every table** | **LIT-B** | PPL is the field's common currency (GPTQ, SparseGPT, SVD-LLM, ASVD all report it), which is why it is secondary-but-required; the context is required because it moves the number by 31 % (D07) | Decided | — |
| V03 | Search fitness objective | Model-level KL on the fitness split (not local error) | Keep | **LIT-A** | EvoPress §3 and OPTISHEAR §3.2 both use a global divergence; DarwinLM explicitly rejects PPL-based search (p. 4) because it overfits the objective — a warning that applies to KL too, hence the held-out test split | Decided | The whole search |
| V04 | Zero-shot evaluation | Supporting only, never search fitness | Keep | **LIT-B** | EvoPress/DarwinLM report zero-shot as a check, not as the objective; using it inside the loop would be DarwinLM's training-aware setting | Decided | — |
| V05 | Benchmark subset | ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional) | Keep: the approved subset (2026-12-13); execution deferred to post-freeze | **LIT-B** | The five-task subset is the de-facto standard in this literature (ASVD, SVD-LLM, EvoPress all report a superset or subset of it); MMLU is optional because 0.5B models are near chance on it | **Decided (adviser-approved 2026-12-13; execution post-freeze)** | Scope; effort (harness + runtime) |
| V06 | Benchmark approval | Confirm the subset with the adviser | Gate closed 2026-12-13; execution deferred, no longer a task | **Proposed** | `CONTRACT` §VII "Adviser approval" | **Closed (approved 2026-12-13)** | — |
| V07 | Parameter reduction | Measure effective retained parameters | Keep; it is the metric that makes ΔMACs = Δparams checkable (S10) | **OWN-E** | `contract` accounting; S10's identity | Decided | — |
| V08 | Checkpoint size | Measure serialized storage | Keep | **ENG** | Disk is the binding resource on this machine; it is also the number readers of ASVD/SVD-LLM compare | Decided | — |
| V09 | Runtime evaluation | Prefill/decode latency and throughput, peak VRAM/RAM | Keep as **supporting**, and only after the main results | **ENG** | `CONTRACT` §VII lists it as "Proposed (Adviser approval)"; the MAC metric is explicitly *not* a speed-up measure (M06), so a latency table is the only honest way to say anything about speed | **Adviser-gated** | Scope; one more experiment class |
| V10 | Runtime measurements | Latency, throughput, peak VRAM, peak RAM | Keep | **ENG** | Same | Decided | — |
| V11 | Runtime workload fixing | Fix hardware, dtype, batch size, input length, generation length, warm-up | Keep | **ENG** | Otherwise the numbers are not comparable to anything, including themselves | Decided | — |
| V12 | KL ↔ PPL token alignment | KL summed over all `T` positions and divided by `T−1`; PPL over `T−1` | **Divide KL by the same count it sums over**, or drop the last position from the sum; assert `n_kl_tokens == n_ppl_tokens` | **OWN-E** | `evaluate.py:48–55`: KL is overstated by `T/(T−1)` (0.2 % at 512). The docstring already claims the stronger property — the code does not implement it (`methodology_audit` §M3) | **Applied 2026-12-14** — `evaluate_test` sums KL over `logits[:, :-1]`, the same T−1 predictions PPL uses, and asserts the two per-batch counts equal | Last-digit KL; the truth of a stated claim |
| V13 | Test coverage | First 40 windows of the test stream, 512 tokens = 20,440 tokens = **6.8 %** of the 299,078-token stream | **Whole stream at 2,048 tokens** (~146 windows, 298,862 tokens) as a **complete non-overlapping tiling** (`arange(n_test)`; 299,008 of 299,078 tokens, 70 remainder tokens dropped); assert no overlap between windows | **OWN-E** | Probe 16 measured the bias on one fixed allocation: prefix 40 × 512 gives dense PPL 16.529 and KL 0.4786; the full stream at the same context gives 17.198, and a 120-window spread sample gives KL 0.5097. So the prefix flatters every model by ~0.67 PPL (4 %) and ~0.03 KL (6 %). A 120-window spread sample reproduces the stream PPL to 0.07 → the fix is *placement*, not only count | **Decided (adviser-accepted 2026-12-13)** | Every headline number; comparability. Cost ≈1 min/config, i.e. no feasibility objection |
| V14 | Interval reporting | Paired bootstrap over windows is the specified interval | Make it the **only** interval reported for arm comparisons | **OWN-E** | Marginal SE on 20 K tokens is 0.0127 KL; the paired SE for near-identical allocations is 0.0006 at 8 K, 40× smaller. Marginal CIs would declare every arm indistinguishable and are the wrong instrument for a paired design (`sampling audit` §3.3; `CHAPTER3_OPEN_ITEMS` D7) | Decided | What can be claimed at 3 seeds |
| V15 | Claimable effect size | Not stated | State the detection floor: **a test-KL difference below ≈0.01 nats/token is invisible to marginal CIs**; arm claims are paired statements, and the operator prize at 10 % whole-model is ≈0.007 | **OWN-E** | Derived in `sampling audit` §3.3 item 5 and `methodology_audit` §F.3; it is the same arithmetic that says the 10 % budget is a null-result regime (R04) | Proposed | The thesis' honesty about which budgets can show an effect |
| V16 | PPL protocol statement | Not stated in tables | State: non-overlapping windows, no cross-window context, exact context length, and that published numbers may use strided windows with maximum context | **OWN-E** | `methodology_audit` §H-bank Q23: ASVD/SVD-LLM use strided windows, so PPL is not comparable across protocols without saying so | Proposed | Whether a PPL comparison to the literature is legitimate |
| V17 | MACs ≠ speed | Never convert counted MACs into a speed-up claim | Keep as a hard rule in Ch. 3–4 | **OWN** | M06 lock; the metric excludes attention products and all elementwise work, which dominate wall-clock at these shapes | **Locked** | — |
| V18 | Latency status | Deferred (not measured) | Keep deferred through the freeze; promise nothing in Ch. 3 | **ENG** | `HANDOFF` §Open 6; `deviation_map` #17–19 | Deferred | — |
| V19 | Naming of the dense-vs-dense residual | `noise_floor` (≈6.5e-6) | Rename to **`dense_roundoff`**, and report a bootstrap SE separately as the actual sampling uncertainty | **OWN-E** | It is float round-off, not statistical uncertainty; the real SE is 700× larger (0.0043 at 8 K). Publishing it as a "noise floor" invites "differences below 6e-6 are noise", which is false (`methodology_audit` §M4) | **Applied 2026-12-14** — the attribute, the constructor argument and the result-JSON keys are `dense_roundoff` | Prevents a wrong statistical claim in Ch. 3 |

## The evaluation sentence that survives review

> "Quality is reported as KL divergence to the dense model and as WikiText-2 perplexity, both computed on the
> same held-out windows at the same context length, with a paired bootstrap interval over windows. The search
> never sees these windows. Counted MACs are an accounting metric, not a speed measurement; latency is reported
> separately or not at all."

## Three numbers to keep in front of the reader

| Quantity | Value | Why it matters |
|---|---|---|
| Marginal SE of test KL, 20,440 tokens | 0.0127 | Bigger than most arm differences → why paired CIs |
| Prefix bias of the current protocol | −0.67 PPL, −0.031 KL | Why the test coverage decision is not cosmetic |
| Dense PPL at 512 vs 2,048 ctx | 17.198 vs 13.076 | Why every PPL table must print its context |

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | V12 (token count), V13 (prefix), V14/V15 (power) registered | `methodology_audit` §M3, §M5, §F.3 |
| 2026-12-12 | V13 escalated to adviser-gated with the measured bias; V16 added | probe 16; `sampling audit` §3.3, §7.4 |
| 2026-12-13 | **V05/V06/V13 accepted by the adviser**: five-task subset approved and deferred; whole-stream 2,048 protocol approved | `ADVISER_PACK` §7 |
| 2026-12-14 | **V12 and V19 applied**: KL is divided by the count it sums over (sum over `logits[:, :-1]`, matching PPL, with an equality assert); `noise_floor` renamed `dense_roundoff` in `KLFitness`, the runners and the result JSONs. Every test-KL value written before this commit carries the old T/(T−1) normalisation | `tests/test_housekeeping.py`; `14_FREEZE_GATE` §4 |
| 2026-12-14 | **V13 wording corrected**: the test stream is a complete non-overlapping tiling (`arange(n_test)`), not "evenly spaced"; at 146 × 2,048 it covers 299,008 of 299,078 tokens | `adapters/qwen.load_splits`; `tests/test_data_separation.py` |
