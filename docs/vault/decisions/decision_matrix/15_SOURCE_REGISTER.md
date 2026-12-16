# 15 · Source register

Every decision that claims literature support points here. **Strength** follows the audit convention:
**A** = explicit in the source at the cited location; **B** = implied by the method/figures but not stated as a
claim; **C** = our inference; **—** = no direct support. All PDFs are in `docs/misc/sources/`.

On 2026-12-12 the eight load-bearing quotes below (rows marked **✓ re-verified**) were re-extracted from the
local PDFs with `pdftotext -layout` and matched as literal substrings; the rest carry the page/line locations
recorded in `docs/audit/methodology/methodology_audit_2026-12-10.md` §B and `docs/audit/methodology/sampling_and_evaluation_audit_2026-12-12.md` §2.

---

## 1. Operators and their mathematics

| # | Claim / decision | Source | Location | What it supports | Strength |
|---|---|---|---|---|---|
| 1 | Layer-wise reconstruction objective `min‖WX − ŴX‖²` | SVD-LLM (arXiv:2403.07378, ICLR 2025) | §3.1 Eq. (1), p. 3 | the shared local objective for both operators | A |
| 2 | Same objective for structured pruning under a mask | DarwinLM (arXiv:2502.07780, COLM 2026) | §3.2 Eq. (3), p. 5 | C01 | A |
| 3 | **"we enforce the number of pruned dimensions in the MLP modules to be a multiple of m = 32"** | DarwinLM | §3.2 "Granularity", p. 6 | C41 (group size) | A ✓ re-verified |
| 4 | **"For attention modules, we prune on a per-head basis … we only consider identifying the pruned columns of the final output matrix"** | DarwinLM | §3.2, p. 6 | C42 (head unit), C46 (snapshot on the output matrix) | A ✓ re-verified |
| 5 | **"we avoid pruning the K and V matrices"** (GQA) | DarwinLM | §3.2 "Granularity" | C42, C51 | A (audit-pinned quote) |
| 6 | Group saliency `tr(W_G (H⁻¹_GG)⁻¹ W_Gᵀ)` | DarwinLM | Eq. (4), p. 5 | C43 | A |
| 7 | Closed-form compensation `Δ = −W_G(H⁻¹_GG)⁻¹H⁻¹_{G,:}` | DarwinLM | Eq. (5), p. 5 | C02 | A |
| 8 | `H = XXᵀ` is the layer-wise Hessian of the reconstruction problem | DarwinLM §3.2; SparseGPT (arXiv:2301.00774) §3 | p. 5; §3 | C06, C71 | A |
| 9 | **"we choose 1 % … dampening … 0.001 to 0.1 appear to perform quite similar"** | SparseGPT | §4 ablation | C13 | A ✓ re-verified |
| 10 | Whitening makes truncation loss equal the discarded singular values | SVD-LLM | Thm 3.2, Cor. 3.3; **"If S is the Cholesky decomposition of XXᵀ, the compression loss L_i equals σ_i"** | C04, C05, C56 | A ✓ re-verified |
| 11 | `W' = U_rΣ_rV_rᵀS⁻¹` | SVD-LLM | §3.1 Eq. (21)–(22) | C05 | A |
| 12 | Whitening-only **(W)** is an ablation, and worse than the full method | SVD-LLM | Table 1 (e.g. 7.94 vs 7.73 PPL at 80 % on LLaMA-7B) | C53 — the asymmetry | A ✓ re-verified |
| 13 | SVD with second-order repair exists **training-free** | SVD-Surgeon (arXiv:2606.23568) | abstract / §1: **"a training-free method that brings the OBS framework to the singular-value basis … closed-form update of the retained singular values"** | C53's remedy | A ✓ re-verified |
| 14 | Output-side (two-sided) curvature improves low-rank much further | OBD-LLM (arXiv:2604.00821) | abstract: **"we achieve 20-40 % better results than … SVD-LLM"** | C07, R14, A09 | A ✓ re-verified |
| 15 | Per-matrix/层 rank allocation is solved | SVD-LLM V2 (arXiv:2503.12340); ASVD §4.4; HiSVD; Duo-SVD | abstracts / §4.4 | why "allocation" alone is not the gap | A |
| 16 | **"ASVD can compress a network by 10%-30%"** | ASVD (arXiv:2312.05821) | abstract | R15: a demonstrated range, *not* a ceiling | A ✓ re-verified |

## 2. Search design

| # | Claim / decision | Source | Location | What it supports | Strength |
|---|---|---|---|---|---|
| 17 | Level-switch mutation with matching step sizes | EvoPress (arXiv:2410.14649, ICML 2025) | §3, Alg. 1, p. 5: **"a second unit is sampled until one with a matching level step size is found"** | E03, C61, C67 | A ✓ re-verified |
| 18 | Equal-cost adjacent levels, one step per block type | DarwinLM | §3.2 "Level Database Generation": **"the (absolute) difference in inference time between adjacent levels is consistent across all levels and modules … all attention / MLPs employ the same step size, but the step size for attention differs from that of MLPs"** | C11, C61 | A ✓ re-verified |
| 19 | A published ladder may use a **fixed absolute** step (1 M weights) | EvoPress | §4 | shows a percentage step is *our* variant | A |
| 20 | (1+λ) elitism, 16/64 offspring | EvoPress | §3, Alg. 1 | E01, E07 | A |
| 21 | Convergence theorem | EvoPress | Thm 3.1: **"any linear fitness function … will be maximized"** | E01 — and the limit: it does **not** cover KL fitness or block-type-specific ladders | A ✓ re-verified |
| 22 | Multi-fidelity selection (tokens grow, survivors shrink) | EvoPress | §3; Table 8 (8 @ 2,048 → 2 @ 16,384 → 1 @ 65,536); **"already around 64K tokens of calibration data … are sufficient"** | E14, D05 | A ✓ re-verified |
| 23 | 4-step token escalation [1024, 2048, 4096, 8192] | DarwinLM | p. 7 | E14 — the closest sibling's schedule | A |
| 24 | Global divergence beats local metrics as a search objective | OPTISHEAR (arXiv:2502.10735) | §3.2 | V03; the anti-additivity argument in B09 | A (per audit; PDF not in the local corpus) |
| 25 | Non-uniform allocation beats uniform and error-monotone | EvoPress §3; DarwinLM §3.2–3.3 | — | R02's comparator set | A |

## 3. The hand rule this thesis tests

| # | Claim | Source | Location | Supports | Strength |
|---|---|---|---|---|---|
| 26 | Hybrid compression is hand-assigned: MLP pruning + attention SVD | SPQ (arXiv:2602.18420, LREC 2026) | **"MLP pruning with max ratio 0.05, attention SVD with 0.94 variance threshold"**, "pruning ratios come from activation statistics, SVD ranks from variance preservation" | B04, R12 | A ✓ re-verified |
| 27 | Sub-layer differentiation: activation-weighted SVD on MHA, gradient-free channel pruning on FFN, plus a low-rank-degree parameter split | LoRAP (arXiv:2404.09695) | abstract / §1: **"the MHA sub-layer … exhibits noticeable low-rank structure, while the FFN sub-layer does not"** | B04, R12, S09 | A ✓ re-verified |

## 4. Selection-reliability precedents (sampling audit §2.3)

| # | Claim | Source | Location | Supports | Strength |
|---|---|---|---|---|---|
| 28 | Token escalation as the population shrinks | EvoPress | p. 2, p. 22 Table 8 | D05, E14 | A |
| 29 | 16 seeds to argue robustness | EvoPress | p. 22 | E09 | A |
| 30 | DarwinLM rejects PPL-based search (overfits the objective) | DarwinLM | p. 4 | V03 | A |
| 31 | Calibration sample insensitivity at 128–256 | SVD-LLM, SVD-LLM V2, Olica, HSP, Search-for-Efficient (see `sampling audit` §2.1 for the nine-row table with quotes) | various | D02 | A |
| 32 | Calibration sample **not** saturating; more is better | SlimGPT; Adaptive-Feature low-rank; Multi-Objective structured pruning ("smaller calibration sets are insufficient") | `sampling audit` §2.1 | D02, D13 — the counter-camp that must appear in the limitations | A |
| 33 | The field's calibration window = the model's maximum | GPTQ ("the full context size of our models"); SparseGPT ("the maximum history of the models we study") | `sampling audit` §2.1 | D13 | A |
| 34 | Whole-test-set evaluation | EvoPress ("perplexity is computed on the entire test dataset"); GPTQ | `sampling audit` §2.2 | V13 | A |

## 5. Prior art that must be acknowledged (novelty boundary)

| Work | What it already does | Distance from ours |
|---|---|---|
| LS-PRISM (*Neural Networks* 192:107909, 2025) | **Per-layer operator selection**: low-rank on selected matrices, unstructured sparsity elsewhere, dynamic ranks, optional LoRA | selection is greedy (retain-if-it-helps), per matrix, unstructured, parameter-budgeted. Ours: searched, per block, structural, MAC-budgeted. **Cite it or the gap claim fails** (R07/R08). Abstract web-verified; PDF not in the local corpus |
| SPQ / LoRAP | fixed hybrid assignment at matched compression | they never test the assignment |
| LPAF (arXiv:2306.14152) | sequential prune → factorise | the deferred extension (A08) |
| LoSparse (ICML 2023), OATS (ICLR 2025), ARMOR (ICLR 2026), global rank+sparsity (2025) | composite low-rank + sparse *within* a matrix | different variable: not an operator choice |
| SVD-LLM V2, HiSVD, Duo-SVD | per-matrix rank allocation | same-operator allocation |
| EvoPress, DarwinLM, ZipLM, GeLaCo, SliMOO, LLM-Sieve, Flextron | search over levels / layers / sub-networks **inside one family** | our search space includes the family |
| OBD-LLM, SVD-Surgeon, LLM Surgeon, OBS/BERT-Surgeon | better curvature or better SVD repair | quality upgrades we do not claim |

## 6. Misuse register (claims the sources do **not** support)

| Claim                                            | Source it cites  | What the source actually says                                                                                               | Action                                                               |
| ------------------------------------------------ | ---------------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| "≈30 % is the practical SVD limit"               | ASVD             | "can compress a network by 10%-30%" — a demonstrated range                                                                  | R15: withdraw                                                        |
| "OBS is second-order in the model loss"          | Hassibi & Stork  | OBS is second-order at a loss minimum with the full Hessian; our use is second-order in a *layer-wise reconstruction* proxy | R13: requalify every time                                            |
| "EvoPress guarantees convergence for our search" | EvoPress Thm 3.1 | proven for **linear** fitness and uniform level steps                                                                       | E01: cite the theorem only as a statement about the family it covers |
| "DarwinLM evaluates on WikiText-2"               | —                | DarwinLM uses FineWeb-Edu (40 × 4,096); no WikiText-2 anywhere                                                              | do not attribute our protocol to it                                  |
| "ASVD/SVD-LLM report PPL at 512 tokens"          | —                | context not reported / 2,048; our 512 number is not comparable                                                              | V16                                                                  |
| "The field uses 512-token calibration windows"   | —                | the field uses the model maximum; 512 is our cost choice                                                                    | D13                                                                  |

## 7. Local corpus, by role

- **Direct support for a decision:** DarwinLM, EvoPress, SVD-LLM, SVD-LLM V2, SVD-Surgeon, OBD-LLM, ASVD, SPQ,
  LoRAP, SparseGPT, GPTQ, LLM Surgeon, Olica, SlimGPT, Heterogeneous SP, Search-for-Efficient, SoLA,
  Adaptive-Feature low-rank, TraceNAS, SliMOO, GeLaCo, EvoP, Repair (depth pruning), LPAF, ZipLM, LoSparse,
  OATS/ARMOR (via the audit), Multi-Objective structured pruning (counter-evidence), Optimal BERT Surgeon,
  **SNIPER / Binary Knapsack (CRAFT, §8)**, **LLM-Sieve (declared quality tolerance, §8)**.
- **Context only, supports no decision:** Movement Pruning, Minitron, shearedLLaMA, Flextron, LoRAPrune,
  Evol-KV, HAMP, HAPE, Adapt-pruner, GPTailor, Týr, FlexibleGPT, LLaMA-NAS, MoE-I2,
  Structured Pruning of LLMs (survey), SliM-style composite papers, the vision-language/survey PDFs.
- **Not in the local corpus, cited from the audits' web verification:** LS-PRISM (abstract), OPTISHEAR,
  Hassibi & Stork (proceedings record).

---

## 8. Budget matching and tolerance (`M11`, `M09`, `B08`)

Full argument, numbers and wording: `docs/audit/methodology/mac_tolerance_defense_2026-12-13.md`.
Quotes below are `pdftotext -layout` extractions of the local PDFs (symbols the extractor drops are
shown as their English sense, never guessed).

| # | Claim / decision | Source | Location | What it supports | Strength |
|---|---|---|---|---|---|
| 35 | The compression target enters as an **inequality**, not an equality: *"DarwinLM aims to find the model with the best sparsity allocation adhering to this constraint"*, `max f(M) s.t. s(M) ≤ T` | DarwinLM (arXiv:2502.07780) | §3 Eq. (1), p. 3 | M11: the band's ceiling is the contract constraint | A |
| 36 | Same form: minimising KL *subject to* the compression constraint `g(·) ≤ C` | EvoPress (arXiv:2410.14649) | §3, p. 4 | M11; the target need not be attained exactly | A |
| 37 | When the target falls between two levels the published procedure is to keep **both neighbouring landings** and take the fittest: *"we initialize by randomly sampling candidates with some units compressed to the next lower level, and others to the next higher level, selecting the fittest among them"* | EvoPress | §3 "Initialization" | M11 + E15: the band brackets the target; the repair/fitness picks the side | A |
| 38 | Cost is kept invariant **by construction**: *"a second unit is sampled until one with a matching level step size is found … This approach ensures that 1) the compression constraint is preserved"* | EvoPress | §3, level-switch mutation | C67, C68; why the residual (not the step) is what a tolerance must cover | A |
| 39 | **Realised ≠ nominal is a named defect with a metric**: *"existing pruners deviate from target compression ratios by up to 33 %"*; CRAFT = observed/target; baselines *"CRAFTs going as low as 0.58"*; Table 8 prints target CR, observed CR, δ and CRAFT side by side (e.g. 50 % → 42.38 %) | SNIPER (arXiv:2608.12953, Binary Knapsack) | abstract; Fig. 1; §C.1 Table 8 | M09/B08: report realised + an adherence ratio per cell; the target-vs-realised gap is a reliability claim, not bookkeeping | A |
| 40 | **0.5 pp is the field's own off-target flag**: *"Sparsity values in red are more than 0.5 % below the target"* (one-sided, unstructured sparsity); the same table compares 49.72 %, 49.79 % against a nominal 50 % | EvoPress | Table 18 note and rows | M11: δ = 0.5 pp is at the conservative end of published practice; comparison practice tolerates 0.2–0.3 pp but that is *not* a matching claim | A (quote) / B (as an anchor for δ) |
| 41 | Declaring a tolerance up front is normal practice, usually in quality space: minimising parameter count *subject to* *"an end-to-end performance tolerance"* ε | LLM-Sieve (arXiv:2505.18350) | §1, Eq. (4) | why declaring δ and a matching margin is not a novelty claim, and why the cost side (SNIPER) needed the fix | A |
| 42 | A **matching** claim is an equivalence claim: *"an upper and lower equivalence bound is specified based on the smallest effect size of interest"*, with bounds **prespecified** | Lakens (2017), Soc. Psych. & Pers. Sci. 8(4):355–362, doi:10.1177/1948550617697177 | abstract; recommendations | M09/B08: the margin is derived from the smallest claimable effect (≈0.007–0.01 KL), not from a round number, and must precede the grid | A |
