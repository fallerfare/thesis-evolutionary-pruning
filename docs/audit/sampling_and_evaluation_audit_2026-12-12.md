# Data-sampling, context-length and evaluation-reliability audit

**Date:** 2026-12-12 · **Branch:** `1.5b` · **Model:** `Qwen/Qwen2.5-0.5B` @ `060db649`
**Scope:** the four sampling parameters (calibration sample, search-fitness sample, calibration
context, test context/coverage) and the statistical validity of the protocol built on them.
**Status:** investigation and recommendation only. No implementation file, configuration or
contract was modified to produce this document. Every recommendation that would touch a frozen or
adviser-gated item is listed in §7.4.

**Correction (2026-12-13):** the grid is **45 runs, not 42** — the runner's default arm list has three
static arms (`fixed_rule`, `uniform_prune`, `uniform_svd`), not two, so it is 4 searching × 3 targets ×
3 seeds (36) + 3 static × 3 targets × 1 seed (9). Every "42" in this document has been restated as 45
and every derived total rescaled; the totals also charge the static arms a full search, which they do
not run (searching-only cost is given alongside). Recount: `seeds_and_reproducibility_audit_2026-12-13`
§2 S2, §6.

**Claim tags.** **[code]** read in the repository at `path:line` · **[measured]** produced by a probe
executed this session on the real checkpoint (probes archived in `docs/audit/probes/`, outputs in
`docs/audit/probes/out/`, commands in §8) · **[calc]** arithmetic on measured or documented numbers,
method stated · **[paper]** checked in the local PDF with the PDF page and the text line ·
**[doc]** stated in `CONTRACT.md` or the Chapter 3 draft · **[deduced]** inference with the mechanism
given · **[unverified]** needs an experiment that was not run.

---

## 0. Verdict

The three *roles* are correctly separated and the analysis plan (paired bootstrap over held-out
windows) is sound. The *sizes* are not: two of the four parameters are justified by criteria that the
data does not meet, one is silently tied to an unrelated knob, and one is not measuring the test split
it claims to measure.

| Dimension | Verdict | One number |
|---|---|---|
| Split isolation (data leakage) | **Sound** | cov/diag/fitness/test draws are disjoint by permutation; `tests/test_data_separation.py` covers it |
| Calibration sample size | **Adequate in effect, unjustified in rule** | the 1 % Frobenius criterion the chapter proposes is *not met at 128 windows* (measured 3.1–11.6 %), and reaching it needs 0.2–13.0 M tokens **[calc]** |
| Search-fitness sample size | **Insufficient for the endgame** | a one-rung move changes KL by 0.0015 nats/token; at 8,192 tokens it is resolved 80 % of the time (paired SE 0.0012) **[measured]** |
| Calibration context length | **Untested choice** | 512 tokens, where the field segments at the model's maximum (2,048 in every OBS-family paper here); never compared to a 2,048-token window at matched tokens |
| Test context and coverage | **Mislabelled and biased low** | 40 × 512 = 20,440 tokens = **6.8 %** of the 299,078-token test stream; dense PPL 16.53 on that prefix vs 17.20 on the stream, compressed KL 0.479 on the prefix vs 0.510 on a 120-window spread sample **[measured]** |
| Feasibility of "just use 64K" | **Affordable only multi-fidelity** | flat 64 K fitness costs 227 h for the 45-run grid, and the dense-logit cache alone is 19.9 GB; 4-stage halving at a 64 K final stage costs 71 h **[measured/calc]** |

**The three findings that matter.**

1. **The covariance rule cannot fire.** To satisfy Chapter 3's "relative Frobenius change < 1 % when
   the subset is doubled", the worst of the nine modules probed would need ~25,000 windows (13.0 M
   tokens); the median ~5,900. At 128 windows the measured doubling change is 3.1–11.6 %, not 1 %.
   The rule must be replaced by an error-stability criterion, which *is* already met (the SVD
   reconstruction residual moves 1.5–2.9 % per doubling at 128 windows) **[measured]**.
2. **8 K tokens is a screening budget, not a selection budget.** In a population of allocations that
   differ by one level swap — the only moves the search makes after it has converged — the mean
   |ΔKL| is 0.0015 nats/token and the 8,192-token paired standard error is 0.0012. Sign accuracy is
   68 % at 2 K, 80 % at 8 K, 93 % at 32 K, 100 % at 64 K **[measured]**. The search is choosing
   between candidates it cannot distinguish, and that is exactly the regime Chapter 3 proposes to
   justify with a 0.90 rank correlation measured against *the same 32 windows* it is trying to grow
   **[doc]**.
3. **The test protocol is a 7 % prefix, not the test split.** Chapter 3 and `CONTRACT.md` say "whole
   WikiText-2 test split"; the code stores and evaluates the **first 40 windows** of the test stream
   **[measured]** and, at 512 tokens, reports a perplexity that is 31 % higher than the same model at
   2,048 tokens (17.20 vs 13.08) and therefore not comparable with published Qwen2.5-0.5B numbers.

**What this audit does not settle.** No search was re-run under a different fitness budget. Whether
32 K or 64 K fitness changes the *final allocation* (rather than the rank order of a fixed
population) is **[unverified]** and is the one blocking experiment in §6.1.

---

## 1. Part I — Current protocol, as specified and as implemented

| Parameter | `CONTRACT.md` §VII | Chapter 3 §3.3 | Implementation (`configs/qwen05_probe.json`) | Previous audit |
|---|---|---|---|---|
| Covariance calibration | "To be finalized" | 128 windows × 512 tokens = 65,536 | `n_cov 128`, `seq_len 512` | not re-measured |
| Calibration context | not separated from sample count | 512 tokens | 512 (`build.calibration.seq_len`) | — |
| Search fitness | "To be finalized" | 32 windows × **512** = 16,384 | `n_fitness 64` stored, **32 × 256 = 8,192 used** | "8,192 tokens; SE 0.0043" |
| Search fitness context | — | 512 | 256 | 256 |
| Test coverage | — | "whole test split" | **40 windows** = 20,440 tokens (6.8 %) | "40-window prefix" |
| Test context | "Initially investigate 2,048" (Proposed) | 2,048 | **512** | 512 |
| Fourth split (`diag`) | not mentioned | not mentioned | `n_diag 16` × 512 = 8,192, feeds `proxy_error_block` and the operator prior | not noticed |
| Grid size | — | 55 configurations | **45 runs** (4 searching arms × 3 seeds + 3 static arms × 1 seed) | "7 arms ⇒ ≈52 h" |

### 1.1 Discrepancies, ranked by consequence

| id | Discrepancy | Evidence | Consequence |
|---|---|---|---|
| **S1** | Test set is a 6.8 % prefix, not the split | `qwen.py:109` `idx_test = np.arange(n_test)`; `n_test 40`; measured stream 299,078 tokens | Reported PPL is 0.67 lower than the same model on the stream, and KL 0.031 lower than on a 120-window spread sample **[measured]**; the number cannot be called "the WikiText-2 test perplexity" |
| **S2** | Fitness is 8,192 tokens, half the chapter's 16,384, at half its context | `configs/qwen05_probe.json:134-140` (`n_seqs 32`, `context_len 256`); `algorithm.py:722-724` | Selection noise ~1.2 SE per one-rung decision (§3.2) |
| **S3** | Test context 512 is *structurally* capped by calibration `seq_len` | `config.py:355` (`evaluation.test.context_len ≤ build.calibration.seq_len`); same cap for fitness at `config.py:347` | The 2,048-token test the contract asks to investigate cannot be configured without rebuilding calibration at 2,048 windows — two independent parameters are welded |
| **S4** | A fourth split exists and is undocumented | `qwen.py:107-108` (`idx_diag`), `database.py:638-700` (`measure_block_errors` on `diag`), 16 windows | Contract §III's "three separate datasets" is wrong; the operator prior (`uniform_operator_rule: proxy`) inherits an 8 K-token estimate |
| **S5** | The two sample-size experiments of Chapter 3 were never implemented | `grep -rn "frobenius\|stability\|spearman" src/ tests/` → no hit; nothing in `tests/` covers calibration or fitness size | The chapter's justification for 128/32 has no artefact behind it; this audit supplies the first measurement |
| **S6** | Grid arithmetic: 55 configs (Ch. 3) vs **45 runs** (code) | `experiments.py:22-23,54,76` (`arm_seeds = seeds[:1] if arm in STATIC`) | Runtime estimates in the earlier audit assume 7 × 3 × 3 runs; the executable grid is smaller — and it is 45, not 42: the runner has three static arms, not two (`seeds_and_reproducibility_audit_2026-12-13` §2 S2) |
| **S7** | The earlier audit's `sd = 0.0242` / `SE = 0.0043` has no committed artefact | `methodology_audit_2026-12-10.md:374-378` is the only source | Cannot be reproduced; this audit's per-window spread is 4–6× larger at the 20 % budget (§3.2), so the earlier SE understates the noise for candidates away from the dense end **[measured]** |

**Not a discrepancy, worth stating:** `evaluate.py` does score test KL and test perplexity on the
*same* tensor and the same token count (`n_tokens 20,440` in `outputs/results/hybrid_t010_s0.json`),
as the contract requires **[code]**.

---

## 2. Part II — Literature and provenance

The corpus is `docs/misc/sources` (40 PDFs; 31 tabulated for calibration in §2.1). Every
row below was read from the PDF text with a line reference; quotes were machine-verified to be exact
substrings of the cited line. **"Not reported" is a finding, not a gap in the search.**

### 2.1 Calibration protocol

| Study | Calibration data | Units | Sensitivity study (what it actually shows) | Source |
|---|---|---|---|---|
| GPTQ | C4, "128 random 2048 token segments" | 128 × 2048 = 262,144 tok | none reported | p.6, line 394 |
| SparseGPT | C4 first shard, 128 segments | 128 × 2048 | **yes**: "decent results even with just a few 2048-token segments … curve flattens quite quickly … we stick to 128 samples" | p.12, lines 749-751 |
| SlimGPT | C4, "256 2048-token sequences" | 256 × 2048 | **yes, and it does not saturate**: "after the sample count reaches 2048, the PPL does not bottom out"; also sweeps sequence length 64→2048 | p.6 line 438; p.10 line 722 |
| Olica | BookCorpus + Alpaca, 256 samples truncated to 128 tokens | 256 × 128 | **yes, insensitive**: samples and length varied 8→2048 (28×), "the PPL changes by at most 2.4" | p.8 line 475 |
| LoRAP | BookCorpus, 128 samples × 128 tokens | 128 × 128 | **yes, and non-monotone in length**: more samples help; longer samples "decreases initially and then increases" | p.14 line 756 |
| LLM Surgeon | WikiText-2 train, 128 sequences × 2048 | 128 × 2048 | none | p.7 line 522 |
| SVD-LLM | WikiText-2, 256 samples (ASVD protocol) | 256 × 2048 (axis) | **yes, insensitive**: count, seed and dataset each ≤3 % PPL | p.6 line 467; p.9 line 694 |
| SVD-LLM V2 | WikiText-2 or C4, 256 | 256 × n.r. | **yes, insensitive**: ≤1 % | p.4 line 309; line 490 |
| Heterogeneous SP | WikiText-2, 256 × 1024 | 256 × 1024 | **yes**: PPL 16.95/15.13/14.88/15.30 at 4/16/64/256 samples; "little change beyond" 16 | p.39 Table D.2 |
| Search for Efficient LLMs | WikiText-2 train, 128 × 2048 | 128 × 2048 | **yes, insensitive**: "128 samples already provide satisfying performance" | p.9 line 690 |
| Adaptive-Feature low-rank | C4, 1,024 × 4,096 | 1,024 × 4,096 | **yes, and it keeps improving** with dataset size (Table 2) | p.7 line 305 |
| SoLA | WikiText-2 + C4, 256 × 4,096 | 256 × 4,096 | **yes**: 32→256 samples changes PPL < 10 % | p.7 line 464 |
| EvoP | WikiText-2, 5 samples × 2048 | 5 × 2048 | fixes the count to the SLEB protocol | p.9 line 502 |
| TraceNAS | FineWeb-Edu, 65,536 tokens per candidate | 16 × 4,096 | **yes**: proxy correlation 0.83 at 4 samples, ~0.90 from 16 | p.19 line 1271 |
| SliMOO | 65,536 tokens/domain, ≤8,192 length | 4 × 65,536 | **yes**: halving 64K→32K recovers the same mask | p.9 line 636 |
| DarwinLM | pruning calibration 2,048 × 4,096; **search uses ≤16 sequences** | 16 × ~4,096 | none; claims sample efficiency | p.7 line 512; p.15 line 998 |
| EvoPress | 8 M tokens for SparseGPT/GPTQ baselines; **~64 K tokens for fitness** | tokens | yes (see §2.3) | p.6 line 347; p.4 line 217 |
| Multi-Objective structured pruning | PPL datasets; calibration-size sweep 512 → 1,024 | samples | **yes, and it contradicts the insensitivity camp**: "The largest accuracy gain occurs between 512 and 1024 samples, suggesting that smaller calibration sets are insufficient to capture task-relevant behavior" | p.8, lines 543-544 | Their task is a *task-specific* latency/accuracy search, not a reconstruction objective — the closest counter-example to "128 is enough" in the corpus |

**A fourth finding about context (not sample size):** the field's 2,048-token window is inherited
from the model's context, not chosen for statistical reasons. GPTQ: the sequence "is split into
non-overlapping segments of width 2048, the full context size of our models" (p.13, line 883);
SparseGPT: "segments of 2048 tokens (the maximum history of the models we study)" (line 808). A
512-token window on a 32 K-context model is therefore below every OBS-family precedent except the two
128-token setups in the corpus (SlimGPT's evaluation, Olica's calibration and evaluation) **[paper]**.

**What the literature does and does not establish.**

- It does **not** establish a standard. The modal regime is 128–256 samples × 2,048 tokens
  (262 K–524 K tokens); this project uses 65,536 tokens, i.e. **4–8× less** than the OBS-family norm,
  and 10× more than EvoP **[calc]**.
- It does **not** justify a sample size with a formal criterion. The closest thing is SparseGPT's
  empirical plateau, which is a judgement from a figure, not a threshold **[paper]**.
- It **contradicts itself** on whether more is better: Olica, SVD-LLM, SVD-LLM V2, HSP and
  Search-for-Efficient report insensitivity at 128–256; SlimGPT and Adaptive-Feature report gains
  continuing to 2,048 samples, and Multi-Objective structured pruning declares sets below ~1,024
  *insufficient* for its task. A thesis that cites one camp as the justification is cherry-picking;
  the defensible move is to measure the sensitivity *for this model and these operators* and report
  the plateau — which is what §3.1 does. The multi-objective caveat is also the strongest
  counter-argument a reviewer can raise against 128, so it belongs in the limitations, not the bin.
- Units are not interchangeable: "samples" (GPTQ pairs), "segments", "sequences", "sentences",
  "windows", "tokens" and oBERT's "1,024 gradients" all appear. Any comparison must normalise to
  tokens, as the last column does.

### 2.2 Evaluation protocol

| Study | Evaluation data | Context | Tokens / coverage | Note |
|---|---|---|---|---|
| EvoPress | WikiText-2 + C4 PPL | not stated | **"The perplexity is computed on the entire test dataset"** (p.7, line 412) | the only paper in the corpus that says this explicitly |
| DarwinLM | **FineWeb-Edu**, 40 × 4,096 | 4,096 | 163,840 | no WikiText-2 anywhere in the paper (`grep -i wikitext` → 0) |
| GPTQ | WikiText-2, whole validation set concatenated, split into 2,048-wide segments | 2,048 | whole split | canonical protocol the field cites |
| SVD-LLM / V2 | WikiText-2 + C4 | **not reported** | not reported | — |
| SlimGPT | WikiText-2 validation | **128** | not stated | eval context ≠ calibration context (2,048) |
| Olica | WikiText-2 | **128** | not stated | — |
| Search for Efficient LLMs | WikiText-2, PTB | 2,048 | not stated | also reports a 128-length ablation |
| SliMOO | WikiText-2, PTB, C4 | not stated | not stated | — |
| GeLaCo | zero-shot benchmarks only | — | — | no PPL protocol at all |

Three consequences for this thesis. (i) **The field's context length is the model's maximum, not a
statistical optimum**: GPTQ segments at 2,048 because that is "the full context size of our models"
(p.13, line 883) and SparseGPT at "the maximum history of the models we study" (line 808). On a
32 K-context model, 512 tokens is a cost-driven deviation, not a matched choice — defensible only
if stated as one. (ii) A **stated subset** is acceptable when the reason is cost and the scope is
named: SparseGPT evaluates C4 on "256 times 2048 encoded tokens … to keep evaluation costs
manageable" while using the full WikiText-2 test set (lines 815-816), and Heterogeneous SP uses "the
first 32 windows" only for on-device CPU figures — "All other perplexity results use the full test
split" (lines 1132-1134). The 40-window prefix is neither: it replaces the split with its beginning
and is still labelled "whole test split". (iii) No paper in the corpus evaluates at 512 tokens, so
there is no direct published comparator for our number; at 2,048 there is (13.08 dense here).

### 2.3 Selection reliability (the load-bearing precedents)

| Study | Practice | Quote / location |
|---|---|---|
| EvoPress | Successive halving over fidelity stages, survivors × tokens per stage | "we may start to evaluate the parent and λ = 64 offspring on less than a single sample … progressively multiply the number of calibration samples as we sift through candidates, reducing … variance" (p.2, lines 103-104) |
| EvoPress | Stage table: unstructured sparsity 8 survivors @ 2,048 → 2 @ 16,384 → **1 @ 65,536**; depth 8 @ 2,048 → 2 @ 32,768 | Table 8, p.22, lines 1468-1472 |
| EvoPress | Why 64 K is "enough": "already around 64K tokens of calibration data … are sufficient to reliably determine the quality of the lightweight model" (Llama-3-8B) | p.4, line 217 |
| DarwinLM | 4-step selection with token escalation **[1024, 2048, 4096, 8192]** | p.7, lines 542-543 |
| DarwinLM | Search-time calibration "at most 16 sequences" | p.7, line 512 |
| SliMOO | 30 generations, population 4, 64 offspring, 128 initial candidates | p.6, line 420 |
| GeLaCo | 64 individuals over 4,096 fitness evaluations | p.6, line 327 |
| EvoPress | 16 independent search seeds to argue robustness (0.61 PPL SD on C4) | p.22, line 1480 |
| Repair (depth pruning) | The only paper that *measures selection fidelity*: "the perplexity optimum is the most accurate subset, or within one standard error of it, in 10 of 14 cases" | line 603 |

The precedent is therefore **not** "use 64 K tokens". It is "escalate tokens as the population
shrinks": EvoPress screens on **<1 sample**, and DarwinLM — the closest methodological sibling, same
λ = 16, same 200 generations — screens on 1,024 tokens and ends at 8,192. This project adopted
DarwinLM's *final* stage as its *only* stage, and adopted EvoPress's 64 K figure as if it were the
floor rather than the ceiling of a schedule **[deduced from the three quotes]**.

No paper in the corpus reports an evaluation-noise estimate for its own metric, and none warns about
overfitting the *search objective* except DarwinLM, which rejects PPL-based search for that reason
(p.4, line 269). Successive halving is a standard multi-fidelity schedule (Karnin et al., 2013; not in this corpus, named
not quoted); the applied precedents here are EvoPress and DarwinLM.

---

## 3. Part III — Measured statistical assessment

All numbers from the five probes in `docs/audit/probes/probe_1{4,5,6,7,8}_*.py` on the real checkpoint
and the `qwen05_probe_v2` database.

### 3.1 Covariance estimation (probe 14)

Nested subsets of the stored calibration permutation, 512-token windows, three layers (0, 11, 23),
three input spaces each (attention query input, MLP input, MLP intermediate).

| Module | rel. Frobenius change, 64→128 windows | cond(H) at 128 | OBS group-set Jaccard vs 128 windows (64 →) | whitened-SVD residual at the rung rank, 64 → 128 |
|---|---|---|---|---|
| L00.intermediate | **9.4 %** | — | 0.875 | 0.1604 → 0.1651 (+2.9 %) |
| L11.intermediate | **11.6 %** | — | 0.935 | 0.1990 → 0.2027 (+1.9 %) |
| L23.intermediate | 5.9 % | — | 0.935 | 0.0804 → 0.0822 (+2.2 %) |
| L00.mlp_input | 3.6 % | 7.4e3 | — | — |
| L11.mlp_input | 6.3 % | 4.1e3 | — | — |
| L23.mlp_input | **10.2 %** | 2.4e4 | — | — |
| L00.layer_input | 3.1 % | 3.0e4 | **1.000** | 0.00505 → 0.00513 (+1.5 %) |
| L11.layer_input | 6.0 % | 1.3e4 | 1.000 | 0.0510 → 0.0516 (+1.2 %) |
| L23.layer_input | 6.8 % | 9.4e3 | 1.000 | 0.0739 → 0.0749 (+1.3 %) |

Reading:

1. **The chapter's stopping rule does not fire at the chapter's sample size.** Every module is above
   the 1 % threshold at 128 windows; the criterion as written would reject 128 *and* 256. A power-law
   fit to the four doublings puts the windows needed for 1 % at 409 (L00 query input) to **25,316**
   (L11 intermediate) — 0.2 M to 13.0 M tokens **[calc]**. At the measured covariance cost (65,536 tokens
   in 9.7 s, hooks included) that is 30 s to 32 min of forward passes before the *first* compression
   decision is taken, to answer a question whose answer no longer matters (see 3).
2. **Attention head selection is already converged at 8 windows** (Jaccard 1.000 for 3-of-14 heads at
   every checkpoint): head saliency gaps are large enough that 4 K tokens suffice. MLP group
   selection is not converged even at 128 (Jaccard 0.875–0.935 vs 128 means 1–2 of 23 groups differ
   at 64 windows).
3. **But the error those groups achieve is stable.** The whitened-SVD residual at the rung rank moves
   1.2–2.9 % per doubling at 128, and 8→128 changes it by +21 % (L00 query), +25 % (L11 intermediate)
   and +52 % (L00 intermediate) — i.e. small samples make candidates look *better* than they are. The
   systematic drift, not the Frobenius norm, is the quantity the database actually uses.
4. **Conditioning is not a risk.** cond(H) ≈ 4e3–3.8e4 on the 896-wide spaces, with the 1 % diagonal
   damping doing its job; no Cholesky failures at any subset size.

**[rec]** Replace the Frobenius rule with an error-stability rule: *the rung's reconstruction error
must move < 3 % when the calibration subset doubles, and the run must record the drift*. Measured,
that rule is satisfied between 64 and 128 windows and violated between 8 and 64 (where the residual
drifts 15–52 %). Keep 128 windows as the floor; 256 is affordable if a second doubling is wanted
(covariance collection for 128 windows costs 9.7 s, so 256 ≈ 20 s, and the build's OBS/SVD work is
unchanged).

### 3.2 Search-fitness reliability (probes 15 and 18)

Two populations, same 128-window (65,408-token) reference sample drawn from training windows outside
cov/diag:

- **Heterogeneous population** (24 feasible 20 % allocations, probe 15): KL 0.515–3.487 nats/token.
- **Endgame population** (a parent plus 12 children that differ by exactly one level swap, probe 18):
  |ΔKL| mean 0.00145, range −0.0048 to +0.0050.

| Fitness budget | Heterogeneous: Spearman vs full | Endgame: sign of a one-rung move correct | Endgame: paired SE of ΔKL | Endgame: P(preferring a truly worse child) |
|---|---|---|---|---|
| 2,048 | 0.954 | 0.68 | 0.00230 | 0.94 |
| 4,096 | 0.970 | 0.74 | 0.00165 | 0.87 |
| **8,192 (current)** | **0.986** | **0.80** | **0.00120** | **0.81** |
| 16,384 | 0.992 | 0.85 | 0.00086 | 0.74 |
| 32,768 | 0.996 | 0.93 | 0.00061 | 0.50 |
| 65,536 | 1.000 | 1.00 | 0.00043 | — (defines the reference) |

Also measured: the marginal (unpaired) SE of a candidate's mean at 8,192 tokens is 0.023 for a
well-behaved candidate (per-window SD 0.098) and 0.114 averaged over the heterogeneous population;
the **paired** SE of a difference is 19× smaller for a one-rung pair (0.0234 → 0.0012) and 45× for a
near-identical pair (probe 15). That is the statistical justification for the
paired bootstrap Chapter 3 already specifies — and a reason not to compare arms by marginal CIs.

Reading:

1. **Rank correlation is a misleading gate.** On a heterogeneous population 8 K tokens already gives
   ρ = 0.986, so a "Spearman ≥ 0.90 against the full 32 windows" test passes trivially and proves
   nothing. The gate has to be measured on candidates that differ by one move — where 8 K gets the
   sign right only 4 times in 5.
2. **The failure mode is efficiency, not bias.** Because the test split is independent, a noisy
   fitness cannot inflate the reported test metric; it wastes generations and makes arms whose
   search converged to different local optima indistinguishable *through the search result*. The
   earlier audit's "the search can improve by twice the effect it is meant to detect" is right in
   spirit but mis-attributed: the measured optimism on this population is ≈0 (−0.0009 at 8 K) because
   the best allocation is 0.33 nats ahead of the field **[measured]**. Using the near-tied population
   instead, optimism over ~3,143 selections is σ√(2 ln N) ≈ 0.0012 × 4.0 ≈ 0.005 nats/token
   **[deduced, independence assumed]** — the same order as the 0.0072 operator prize the earlier
   audit measured at the 10 % budget, and a better argument for a larger endgame budget than the
   heterogeneity-inflated figure.
3. **A single-rung move is below the noise floor of *any* affordable sample.** Mean |ΔKL| = 0.00145;
   even the 65,536-token paired SE is 0.00043 (3.4 SE). 64 K resolves the median move at ~3σ, which
   is why the endgame stage is the one worth paying for.

**[rec]** Adopt a staged schedule rather than moving the single budget: screen at 8,192 tokens
(unchanged, cheap), re-evaluate the surviving offspring (4 survivors) at 32,768, and re-evaluate the
per-arm finalists at 65,536 on a **disjoint** fitness block (permutation indices 272–400, i.e. 128
windows × 512 tokens that no other split uses). This is DarwinLM's 4-step halving at this model's affordable sizes, and it costs 3.2×
less than a flat 64 K budget **[measured, §4.4]**.

### 3.3 Final-test reliability (probe 16)

WikiText-2 raw test, 299,078 Qwen tokens, one fixed 20 % allocation (fixed-rule: 24 SVD + 23 prune
blocks, whole-model reduction 20.25 %):

| Protocol | Context | Tokens | Dense PPL | Compressed KL |
|---|---|---|---|---|
| Current: first 40 windows | 512 | 20,440 | **16.529** | **0.4786** (SE 0.0127, CI 0.454–0.504) |
| Spread sample, 120 windows | 512 | 61,320 | 17.268 | 0.5097 (SE 0.0096, CI 0.492–0.529) |
| Full stream | 256 | 297,840 | 21.305 (CI 20.81–21.81) | — |
| Full stream | **512** | 298,424 | **17.198** (CI 16.71–17.68) | — |
| Full stream | 1,024 | 298,716 | 14.657 (CI 14.18–15.23) | — |
| Full stream | **2,048** | 298,862 | **13.076** (CI 12.56–13.62) | — |

Reading:

1. **Coverage bias is real and one-directional.** The 40-window prefix reports 16.53 PPL and 0.479
   KL; the stream at the same context gives 17.20 PPL, and a 120-window spread sample gives ~0.510
   KL (the full-stream KL was not run — that is §6.3) — the protocol flatters every model by ~0.67 PPL
   (~4 %) and ~0.03 nats/token (~6 %). A 120-window spread sample reproduces the stream PPL to within
   0.07, so the fix is window *placement*, not only count **[measured]**.
2. **Context dominates the absolute number.** 13.08 (2,048) → 17.20 (512) is +31 % PPL on the same
   weights. Any table that prints "WikiText-2 PPL" without the context invites a comparison with
   published 2,048-token numbers that the result would lose by 4 PPL.
3. **Longer windows do reduce per-window spread**, as Chapter 3 claims: per-window NLL SD falls
   0.390 → 0.349 → 0.322 → 0.283 at 256/512/1,024/2,048, and the SE of the mean NLL falls
   7.1e-4 → 5.2e-4 **[measured]**. But the effect on the *estimate* is dominated by the systematic
   context effect, not by the variance reduction.
4. **The test budget is not the binding constraint.** A whole-stream 2,048-token evaluation is ~1 min
   per configuration at the measured 0.05 ms/token prefill (≈299 K tokens × 2 forwards). For 45 runs
   that is under an hour, against 21–26 h of search **[calc]**. There is no feasibility reason to keep a
   40-window test.
5. **A test KL difference below ~0.01 nats/token is invisible to marginal CIs.** With per-window SD
   0.080, SE 0.001 needs 6,412 windows (3.3 M tokens) — more than the corpus has. Arm comparisons
   must therefore be paired (same windows, per-window differences, bootstrap), which is what Chapter
   3 §3.5 already prescribes; the paired SE for the near-identical allocations in probe 15 is 0.0006
   at 8 K tokens, 40× smaller than the marginal SE.

---

## 4. Part IV — Recommended protocol

Every row states value, rationale, literature, own evidence, cost, and residual uncertainty. Costs
are measured on this machine (RTX 4060 8 GB, 32 GB RAM).

### 4.1 Calibration sample: **128 windows → 256 windows × 512 tokens (131,072 tokens)**

- **Rationale.** 128 is empirically adequate for the *error proxy* (1.2–2.9 % drift per doubling) but
  not converged, and the first doubling is nearly free. 256 halves the systematic underestimate that
  the database's `proxy_error` and the operator prior inherit.
- **Literature.** 128–256 samples × 2,048 tokens is the modal regime (GPTQ, SparseGPT, LLM Surgeon,
  SVD-LLM, HSP); Olica/SVD-LLM report insensitivity at 256 — so 256 is inside the band on both
  camps' evidence, and 128 is at its lower edge **[paper]**.
- **Own evidence.** Probe 14 (table in §3.1); covariance collection 128 windows = 9.7 s, so 256 ≈ 20 s.
- **Cost.** +10 s of covariance collection; memory unchanged (the accumulators are one matrix per space
  and layer regardless of window count); database size unchanged; the OBS/SVD build (455 s) unchanged.
- **Uncertainty.** Whether 256 changes any *rung selection* is untested. Cheap to test (§6.2).

### 4.2 Search fitness: **staged 8,192 → 32,768 → 65,536, never a flat 64 K**

- **Concrete schedule.** Generation loop unchanged (λ = 16, 200 generations). Stage 1 evaluates all
  16 offspring at 8,192 tokens (as now). Stage 2 re-evaluates the top 4 at 32,768. Stage 3
  re-evaluates the top 1 (and the parent) at 65,536 **from a disjoint fitness block**. Elitism uses
  the stage-3 number for the parent.
- **Rationale.** The decisions that matter (which survivor becomes the parent) are exactly the
  near-tied ones; 8 K gets their sign right 80 % of the time, 32 K 93 %, 64 K 100 % **[measured]**.
  Screening does not need that resolution.
- **Literature.** EvoPress stages (<1 sample → 2,048 → 16,384 → 65,536); DarwinLM [1024, 2048, 4096,
  8192]; both halve the population as tokens grow **[paper]**.
- **Cost (measured).** eval 0.64 s at 8 K, 2.72 s at 32 K, 5.65 s at 64 K; a 4-stage halving schedule
  costs 3.2× less than a flat final-stage budget, i.e. **71 h** for the 45-run grid at a 64 K final
  stage, or **34 h** at a 32 K final stage, versus **227 h** flat at 64 K and **26 h** at today's
  flat 8 K (21 h for the 36 searching runs alone). RAM: the dense-logprob cache is 9.96 GB at 32 K and **19.91 GB at 64 K** (fp16, CPU) —
  the 64 K stage must stream the dense reference per batch instead of caching it, or the process
  will sit at the 32 GB system limit.
- **Config changes.** `build.calibration.n_fitness` 64 → 128 (the second block is disjoint); new
  `search.fitness.schedule` with `[8192, 32768, 65536]` and `survivors [16, 4, 1]`
  **[requires implementation change]**.
- **Uncertainty.** Whether the schedule changes final allocations, as opposed to rank order, is
  **[unverified]**; §6.1 is the experiment.

### 4.3 Calibration context: **keep 512 as the primary, add one 2,048 × 32 arm**

- **Rationale.** The field's 2,048-token window is inherited from model context, not chosen for noise
  (GPTQ: "the full context size of our models"; SparseGPT: "the maximum history of the models we
  study") **[paper]**. The matched-norm ablation is therefore 2,048 × 32 = the same 65,536 tokens,
  not 1,024 × 64. LoRAP is the warning that the trade is not monotone — longer samples lower PPL
  "initially and then increases" (line 756) — and Olica's 128-token calibration is competitive
  (lines 364-366), which is why 512 stays the primary rather than being replaced outright.
- **Own evidence.** None at matched tokens. The probe would repeat probe 14 at 2,048 × 32 and compare
  the SVD-residual drift and the selected group sets against the 512 × 128 estimates.
- **Cost.** A second database build at `seq_len 2048` (~8 min); the covariance pass handles the same
  65,536 tokens either way.
- **Uncertainty.** Genuine, and it is the one parameter where the corpus both disagrees and explains
  why (context maximum vs cost).

### 4.4 Test context and coverage: **whole test stream, 2,048 tokens, same windows for KL and PPL**

- **Concrete.** Store all ~146 non-overlapping 2,048-token test windows (298,862 tokens); evaluate
  KL and PPL on all of them; report a paired bootstrap CI over windows; state the context in every
  table. If a 512-token context is kept for a specific ablation, report the full-stream 512 number
  (17.20 dense) beside it as the reference point.
- **Rationale.** The 40-window prefix is biased low by 0.67 PPL / 0.03 KL and covers 6.8 % of the
  split; the whole stream costs ~1 min per configuration and removes both problems. 2,048 makes the
  number comparable to published Qwen2.5-0.5B WikiText-2 results (13.08 dense here). It is *not* the
  field's context rule — the field segments at the model's maximum (GPTQ, SparseGPT) — so the choice
  is comparability, and it should be stated as such rather than as a statistical optimum.
- **Literature.** EvoPress: "perplexity is computed on the entire test dataset"; GPTQ: whole
  validation set in 2,048-wide segments; DarwinLM evaluates on 163,840 test tokens **[paper]**.
- **Cost.** ~1 min/config (measured 0.05 ms/token × 2 forwards × 299 K tokens) + 2.4 GB transient
  logits per window; 45 configs ≈ 48 min.
- **Config changes.** Decouple the test window length from `build.calibration.seq_len`
  (`build.calibration.test_seq_len`, `n_test` 146) **[requires implementation change]**; today
  `config.py:355` forbids a 2,048 test context when calibration uses 512.

### 4.5 The `diag` split: **document it, and give it the same 8 K-token caveat**

`diag` (16 × 512 = 8,192 tokens) feeds `proxy_error_block`, which drives `uniform_operator_rule:
proxy` and therefore the *initial* operator assignment of every arm. That is an 8 K-token estimate
steering the search's starting point. Either raise it to 32 windows (one extra forward pass, ~5 s) or
state in the contract that the prior is 8 K-token-derived **[requires contract amendment: the split
count goes from three to four]**.

---

## 5. Part V — Feasibility, measured

| Fitness tokens | s/eval (measured) | Full 45-run grid | Dense-logprob cache (fp16) | Peak VRAM |
|---|---|---|---|---|
| 8,192 (current) | 0.66 | **26.5 h** | 2.49 GB | 4.59 GB |
| 16,384 | 1.31 | 52.3 h | 4.98 GB | 4.59 GB |
| 32,768 | 2.72 | 109.5 h | 9.96 GB | 4.59 GB |
| 65,536 | 5.65 | **226.7 h (9.4 d)** | **19.91 GB** | 4.59 GB |
| 131,072 | 10.77 | 431.9 h (18.0 d) | **39.83 GB — exceeds 32 GB RAM** | 4.59 GB |
| 4-stage halving, 32 K final | — | **34.2 h** | 9.96 GB | 4.59 GB |
| 4-stage halving, 64 K final | — | **70.8 h** | 19.91 GB (or stream) | 4.59 GB |

Grid = **45 runs** (`experiments.py` defaults: 4 searching arms × 3 targets × 3 seeds + 3 static arms ×
3 targets × 1 seed). These totals charge every run a full 3,201-evaluation search, which overstates the
9 static arms; the 36 searching runs alone are **21.1 h** flat 8 K and **56.7 h** staged at a 64 K final
stage. Peak VRAM is 4.59 GB for the forward-plus-KL timing and 5.73 GB
inside the full search loop (profile), both under the 8 GB contract limit. Two caveats: the profile of
a 10-generation run measured 0.97 s/eval rather than 0.66 s (it includes the compressor apply and runs
inside the search loop), so treat 0.66 as a lower bound and 0.97 as the in-search number; and
`init_restarts: 3` adds 2 evaluations per run, immaterial at this scale. 128 K fitness is **not** a
candidate: the cache alone is larger than system RAM.

**Full-test evaluation is not a cost driver**: ~1 min/config for 2,048-token whole-stream KL+PPL,
against 25 h of search. The binding constraint is the fitness loop, not the test.

---

## 6. Part VI — Validation experiments before freezing

Ranked; each is cheap relative to the run it protects.

| # | Experiment | Why it is decisive | Cost | Blocking? |
|---|---|---|---|---|
| 6.1 | One 200-generation hybrid run at the *staged* schedule, same seed and same `init_chromosome` as the 8 K run; compare final allocation, test KL/PPL, and history | The only way to know whether fitness budget changes the *result* rather than the rank order of a fixed population. Everything in §4.2 rests on it | 0.7 h (8 K baseline) + 1.8 h (staged) | **Yes** |
| 6.2 | Re-run probe 14 at 256 windows (one config edit, no rebuild) | Confirms the error-stability rule is satisfied with margin, and whether any rung selection changes | 12 min | Yes (methodology freeze) |
| 6.3 | Evaluate 3 configurations (dense, fixed-rule, one searched) on the whole 2,048-token test stream *and* the 40-window/512 protocol; record the bias | Converts S1 from "measured for one allocation" to "measured across the result range" | 15 min | No, but needed before Chapter 4 numbers are final |
| 6.4 | Post-hoc paired-bootstrap power on the pilot grid: per-window KL vectors, paired differences, 95 % CI per arm pair | Decides whether arm-level claims are supportable at 3 seeds, or whether the paper must report effect sizes without significance | 0 GPU, minutes | No |
| 6.5 | 2,048 × 32 calibration arm (matched 65,536 tokens) | The one literature-disputed choice: GPTQ/SparseGPT window = model maximum, LoRAP non-monotone length, Olica 128-token competitive | 8 min build | No |

---

## 7. Part VII — Decision table and Chapter 3 guidance

### 7.1 Decision table

| Parameter | Current | Recommended | Evidence | Confidence | Required validation | Status |
|---|---|---|---|---|---|---|
| Calibration windows | 128 × 512 | **256 × 512** | probe 14: 1.2–2.9 % residual drift at 128; 128–256 modal in corpus | Medium-high | 6.2 | Requires implementation change (config); contract row "covariance calibration sample size" becomes *supported* |
| Calibration criterion | rel. Frobenius < 1 % on doubling | **reconstruction-error drift < 3 % on doubling** | probe 14: 1 % needs 0.2–13.0 M tokens | High | 6.2 | **Requires adviser approval** (methodology wording) |
| Calibration context | 512 | 512 primary + one 2,048×32 arm | GPTQ/SparseGPT window = model maximum; LoRAP non-monotone; Olica 128 competitive | Low | 6.5 | Provisionally supported |
| Fitness budget | 8,192 flat | **8,192 → 32,768 → 65,536 staging** | probe 18: sign accuracy 0.80/0.93/1.00; probe 17: 3.2× saving | High on the mechanism, medium on the outcome | 6.1 | Requires implementation change |
| Fitness context | 256 | 256 for screening, 512 for finalist stage | same probe; cfg cap at `seq_len` | Medium | 6.1 | Requires implementation change (`config.py:347`) |
| Test coverage | 40 × 512 (6.8 %) | **whole stream (~146 × 2,048)** | probe 16: prefix bias −0.67 PPL / −0.03 KL | High | 6.3 | **Requires adviser approval** (contract §VII row "final test context length") |
| Test context | 512 | **2,048** | probe 16: 13.08 vs 17.20 PPL on identical weights | High | 6.3 | Requires implementation change (`config.py:355`) |
| `diag` split | 16 × 512, undocumented | 32 × 512, documented as a fourth split | code: prior depends on it | Medium | — | **Requires adviser approval** (splits go 3 → 4) |
| Grid size | 45 runs (code) / 55 (Ch. 3) | state 45, or equalise the 3 static arms to 3 seeds (63) | `experiments.py:76` | High | — | Documentation fix (applied 2026-12-13) |

### 7.2 What Chapter 3 must change after the freeze

Only these passages; the rest of the chapter stands.

1. **§3.3 "Sources and selection"** — replace "the first 128 windows … following 32 to search
   fitness" and the 2,048-token test sentence with the final numbers and, critically, **state that
   the test windows are drawn from the whole test stream, evenly spaced**, not from its beginning.
2. **§3.3 sample-size paragraph** — delete the 1 % Frobenius rule and the "Spearman ≥ 0.90 against
   all 32 windows" rule. Both are refuted by measurement (the first cannot be met at any affordable
   size; the second is passed trivially by a heterogeneous population). Replace with the two criteria
   actually used: *error drift < 3 % on doubling* for calibration, and *sign accuracy of one-rung
   moves ≥ 0.90* for the fitness schedule.
3. **Table 3.5** — four splits, not three; add `diag` with its role (executed per-block error and the
   operator prior) and its size.
4. **§3.5 "Metrics" and "Runs and analysis"** — state the evaluation context with every number, the
   coverage (whole stream), and the paired bootstrap as the *only* interval reported (marginal CIs on
   20 K tokens are too wide to be informative: SE 0.0127 on the current protocol).
5. **Table 3.6 and the run count** — reconcile 55 configurations with the **45** the runner executes
   (static arms use one seed, not three, and there are three of them), and state the fitness schedule rows.

### 7.3 Suggested wording (only after the freeze)

> "The covariance sample size is chosen by an error-stability criterion rather than by convergence of
> the covariance matrix itself: for the sample to be accepted, the reconstruction error of every rung
> must change by less than 3 % when the calibration set is doubled. At 256 windows of 512 tokens this
> criterion is met; the relative Frobenius change at the same sample is projected to remain 1–8 %, and
> reaching 1 % would take 0.2–13 million tokens without changing any retained rung, so the stricter
> rule was rejected as uninformative about the decision it was meant to protect."

> "Search fitness is staged: all offspring are screened on 8,192 tokens, the surviving four are
> re-evaluated on 32,768, and the parent-versus-best comparison is made on 65,536 tokens drawn from a
> disjoint block of the training stream. This follows the staged schedules of EvoPress and DarwinLM
> and is justified here by a measurement: a one-level swap changes KL by 1.5 × 10⁻³ nats/token, which
> an 8,192-token sample resolves with 80 % sign accuracy and a 65,536-token sample with 100 %."

### 7.4 Items requiring adviser approval

| Item | Why it is gated |
|---|---|
| Replacing the 1 % Frobenius / 0.90 Spearman stopping rules | Changes a criterion written into the approved methodology |
| Whole-stream test evaluation at 2,048 tokens (from 40 × 512) | `CONTRACT.md` §VII row "final test context length" is marked *Proposed*, and §III's three-split description is affected |
| Adding the `diag` split to the contract | The contract says three datasets; the code has four |
| Fitness staging | It changes the number of fitness evaluations per candidate, i.e. the search budget's cost model in §VII ("Population and offspring size" is still listed as unresolved) |

---

## 8. Limitations of this audit

- The calibration and fitness populations are **random or single-swap allocations**, not the
  finalists of a converged 200-generation run. The mechanism (paired noise vs move size) transfers;
  the exact numbers may not.
- The reference "truth" in probe 18 is a 65,536-token estimate, not a ground truth: at that budget the
  paired SE is 0.00043, so its 95 % half-width (0.0008) is about 60 % of the median move (0.00145).
  Treat the 100 % sign accuracy as "≥ 97 %" and read the 32 K figure (0.93) as the more conservative
  estimate; both are measured against a reference that is itself uncertain.
- The probes use the `qwen05_probe_v2` database and one seed for the candidate population. The
  conclusions about *sizes* are geometry-driven; the 1.5B geometry would need its own run for the
  numbers (the rule, not the value).
- No search was re-executed under a changed fitness budget (§6.1). Every statement about how the
  *search trajectory* would change is labelled **[unverified]**.
- Probe 14 covered three layers and three input spaces, not all 48 blocks. The layer-0/11/23 sample
  was chosen to span depth; a pathological middle layer cannot be excluded.
- The calibration-size conclusion is **model- and operator-specific**. One paper in the corpus
  (multi-objective structured pruning, a task-specific accuracy/latency search) declares sets below
  ~1,024 samples insufficient for its objective; that is a different estimation problem from an
  input-activation covariance, but it is the counter-example a reviewer is most likely to cite, and
  §6.2/§6.5 are the experiments that answer it here.
- "Whole test stream" here means the `wikitext-2-raw-v1` test text tokenised with the Qwen tokenizer
  (299,078 tokens), joined with blank lines, no filtering — the same construction the build uses.

---

## 9. Reproducing the numbers

From the repository root, with the project interpreter (≈25 min total, GPU):

```bash
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_14_cov_stability.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_15_fitness_reliability.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_16_test_coverage.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_17_runtime_scaling.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_18_near_tied.py
```

Outputs: `docs/audit/probes/out/probe_1{4,5,6,7,8}_*.json`. Probe 15 and 18 write
`_cfg_fit128.json` beside the outputs — a copy of `configs/qwen05_probe.json` with
`n_fitness = 128`, used only to obtain a 65,536-token fitness sample; it is not a project config.

**Probe 14 — covariance (printed table).** See §3.1; the raw JSON carries the 152-group saliency
vectors, the removed indices at each checkpoint, and the per-checkpoint SVD residual.

**Probe 15 — fitness, heterogeneous population (printed table).**

```
T=  2048  w= 4  rho=0.954  tau=0.864  top1=0.54  optimism=+0.00012  se_cand=0.20372
T=  4096  w= 8  rho=0.970  tau=0.902  top1=0.55  optimism=-0.00303  se_cand=0.15346
T=  8192  w=16  rho=0.986  tau=0.939  top1=0.55  optimism=-0.00087  se_cand=0.11424
T= 16384  w=32  rho=0.992  tau=0.957  top1=0.57  optimism=+0.00107  se_cand=0.08266
T= 32768  w=64  rho=0.996  tau=0.975  top1=0.65  optimism=+0.00007  se_cand=0.05916
T= 65536  w=128 rho=1.000  tau=1.000  top1=1.00  optimism=-0.00000  se_cand=0.04206
```

**Probe 18 — fitness, one-rung population (printed table).**

```
T=  2048  sign_acc=0.68  se(delta)=0.04528  se(paired)=0.00230  P(worse pick)=0.94
T=  4096  sign_acc=0.74  se(delta)=0.03268  se(paired)=0.00165  P(worse pick)=0.87
T=  8192  sign_acc=0.80  se(delta)=0.02339  se(paired)=0.00120  P(worse pick)=0.81
T= 16384  sign_acc=0.85  se(delta)=0.01708  se(paired)=0.00086  P(worse pick)=0.74
T= 32768  sign_acc=0.93  se(delta)=0.01224  se(paired)=0.00061  P(worse pick)=0.50
T= 65536  sign_acc=1.00  se(delta)=0.00868  se(paired)=0.00043  P(worse pick)=n/a (reference)
```

**Probe 16 — test coverage (printed).**

```
WikiText-2 raw test: 299,078 tokens
dense L= 256: 1168 windows, 297,840 tokens, PPL 21.305 [20.815, 21.812]
dense L= 512:  584 windows, 298,424 tokens, PPL 17.198 [16.708, 17.683]
dense L=1024:  292 windows, 298,716 tokens, PPL 14.657 [14.184, 15.231]
dense L=2048:  146 windows, 298,862 tokens, PPL 13.076 [12.563, 13.624]
dense first 40x512: PPL 16.529 (6.8 % of the stream)
dense spread 120x512: PPL 17.268
KL fixed-rule 20 %: prefix40 0.4786 (SE 0.0127) | spread120 0.5097 (SE 0.0096) | gap -0.0310
```

**Probe 17 — runtime (printed).**

```
T=   8192  forward 0.420s  full eval 0.641s  cache  2.49 GB fp16
T=  16384  forward 0.742s  full eval 1.287s  cache  4.98 GB fp16
T=  32768  forward 1.520s  full eval 2.717s  cache  9.96 GB fp16
T=  65536  forward 3.287s  full eval 5.645s  cache 19.91 GB fp16
T= 131072  forward 6.212s  full eval 10.773s cache 39.83 GB fp16   <- exceeds 32 GB RAM
grid 45 runs x 3201 evals: 8K 26.5h | 16K 52.3h | 32K 109.5h | 64K 226.7h | 128K 431.9h
4-stage halving: 32K final 34.2h | 64K final 70.8h (3.2x saving)
```
