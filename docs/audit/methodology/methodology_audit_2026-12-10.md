# Methodology and Research-Direction Audit — EvoHybrid-SLM

**Date:** 2026-12-10 · **Branch:** `main` (merge of `alignment-v2`, `4ca95e7`) · **Auditor stance:** independent,
adversarial panelist. Nothing below assumes the current methodology is correct because it is documented.

**Evidence base used**

| Source class | What was read |
| --- | --- |
| Project documents | `AGENTS.md`, `docs/vault/CONTRACT.md`, `HANDOFF.md`, `README.md`, `docs/vault/deviation_map.md`, `docs/misc/CHAPTER3_OPEN_ITEMS.md`, `thesis_paper_proper.tex` (Ch. 1–2 draft) |
| Implementation | All 3,391 lines of `src/evohybrid/` (`contract.py`, `config.py`, `database.py`, `algorithm.py`, `adapters/qwen.py`, `evaluate.py`, `baselines.py`, `benchmark.py`) |
| Local literature (18 PDFs in `docs/misc/cited`, superset in `…/pruning/sources`) | Full text of DarwinLM, SVD-LLM, SVD-LLM V2, EvoPress, ASVD, SPQ, LoRAP, LoSparse, OATS, LPAF, ZipLM, SVD-Surgeon, OBD-LLM, LLM-Surgeon, SparseGPT, OPTISHEAR, Flextron, Minitron, shearedLLaMA, Pruning-vs-Training; abstracts/related-work for the rest |
| External | Bibliographic verification for Hassibi & Stork (1992/93); prior-art search for per-layer operator selection (LS-PRISM, ARMOR, Duo-SVD, HiSVD, global rank+sparsity) |
| **Own measurements** | Seven executed probes on the real Qwen2.5-0.5B checkpoint and the local `qwen05_probe_v2` database (§Appendix). Every number marked *measured* below comes from those runs, not from recollection. |

Two conventions in this document: **(i)** *measured* means I ran it; **(ii)** a claim attributed to a paper
was checked against the PDF text. Where I could not verify page/equation numbers I say so instead of guessing.

**Remediation tracker.** §K records which Stage I items have landed in the code base since this audit, with
re-runnable evidence, and which are deliberately deferred to the writing pass. §I Stage 1 carries a status
column as well. Numbers in §K.2 supersede the Appendix's S2 table.

---

## A. Executive audit report

### A.1 Verdict in one paragraph

The **research direction is defensible; the current implementation is not yet able to support it.** The
question — does search over *operator identity* per block beat fixed assignment and single-operator search at
matched MACs — is a real, narrow, and legitimately open question. The MAC accounting is exact (I re-derived
it), the OBS operator is mathematically correct and empirically valuable (compensation and group selection are
each worth ~2× KL, jointly 4.1× — *measured*), the data separation is real, and the reproducibility scaffolding
hashes/JSON/seeds is above the norm for an undergraduate thesis. **But the SVD operator is currently invalid for
24 of the 48 searchable blocks** because the whitening covariance for `gate_proj`/`up_proj` is collected in the
wrong activation space. The consequence is not subtle: the all-SVD arm reaches WikiText-2 perplexity **327.0 at
the 10% budget and 298,139 at the 30% budget**, and the "local proxy prefers SVD" observation that motivated a
design decision is an artefact of the same bug. Every prune-vs-SVD statement produced so far — including the
20-generation probe in `HANDOFF.md` — must be withdrawn and re-run.

### A.2 Scores

| Dimension | Assessment | Basis |
| --- | --- | --- |
| Research-gap defensibility | **Adequate, narrowly** | Gap is real but crowded (LS-PRISM, ARMOR, Duo-SVD, HiSVD, global rank+sparsity, OPTISHEAR). Survives only if phrased as *discrete structural-operator choice at block granularity under an exact counted-MAC budget*. |
| Literature support for the two operators | **Strong** | DarwinLM Eq. 3–5 is reproduced faithfully; SVD-LLM Eq. 21–22 and Thm 3.2 are reproduced faithfully (modulo one bug and one missing step). |
| Mathematical correctness of OBS | **Strong** | Saliency, compensation, and the inverse downdate all check out; verified numerically in the DB tests and by my ablation. |
| Mathematical correctness of SVD | **Broken as built** | Correct formulas, wrong covariance for `gate`/`up`. Fix is one hook; effect is measured (§E.4). |
| Fairness of the comparison | **Currently unfair, in the direction that flatters pruning** | OBS ships its full closed-form method; SVD ships an ablated variant (no sequential update) *and* is additionally broken by the bug. |
| Research-question ↔ experiment mapping | **Incomplete** | RQ1/RQ3 are testable; RQ2's most interesting half (attention-vs-MLP *budget* split) is not reachable by the current mutation operator. |
| Statistical power | **Insufficient** | Fitness = 8,192 tokens; measured SE 0.0043 nats/token; selection over ~3,143 evaluations implies optimism ≈ 0.015, **larger than the plausible operator-choice prize at the 10% budget (≈0.007, measured)**. |
| Feasibility | **Confirmed for the measured subset** | 0.925 s/eval, 5.73 GB peak VRAM, 3.95 GB DB, 48 tests (35 fast pass now). Full grid 144–240 h is plausible but unrun. |
| Proposal-defense readiness | **Not yet** | Two of three headline claims would fail under cross-examination today (SVD is broken; the 10% budget is a null-result regime by construction). One (OBS value) is now *stronger* than the documentation claims. |

### A.3 The five most serious weaknesses, ranked

1. **C1 — SVD covariance-space bug.** `gate_proj`/`up_proj` are whitened with the covariance of the *attention*
   input, not the MLP input. Reported local error 1.0%, actual block-output error 34.5%, actual model KL 1.66 at
   9.9% MLP reduction. Fixing the covariance (measured) moves that KL to 0.62. Invalidates the SVD-only arm,
   the all-SVD "uniform" baseline, the D9 proxy prior, and the prune-beats-SVD conclusion.
2. **C2 — The search cannot move budget between attention and MLP.** Level swaps are strictly within a block
   type, so each type's total counted MACs is a constant fixed at initialisation. The chromosome is advertised
   as "operator and level for every one of 48 blocks"; in fact it is two independent within-type redistributions
   plus operator bits. Attention is only **12.31%** of target-block MACs, so the operator-choice lever is
   structurally capped.
3. **C3 — The fitness sample is too small for the number of selections made.** 32 windows × 256 tokens =
   8,192 tokens. Measured SE 0.0043; expected winner's-curse over thousands of candidates ≈ 0.015 nats/token;
   measured prize for the best possible attention-operator swap at the 10% budget ≈ 0.007. The search is
   currently capable of "improving" by more than the effect it is supposed to detect.
4. **H1 — The local proxy is not a functional error for pruning.** The MLP prune proxy averages errors from
   zeroing `gate`/`up` rows, which have no effect on the block output once the matching `down` columns are gone;
   the attention prune proxy does the same with `q` rows. The proxy therefore over-penalises pruning and
   under-reports the SVD gap. This is the *second* reason the "proxy prefers SVD" result appeared.
5. **H2 — Asymmetric operator completeness.** OBS is implemented at full strength; SVD is implemented as
   SVD-LLM(W), the paper's own ablated variant. SVD-LLM reports that (W) vs full is 10.10 vs 7.73 PPL on
   LLaMA-2-7B and **22.71 vs 5.14–5.63 on LLaMA-30B** at 20% compression — i.e. the ablation can be catastrophic.
   Two *training-free* upgrades are sitting in the same folder (SVD-Surgeon, OBD-LLM) and neither adds
   fine-tuning time.

### A.4 What is already strong and should not be touched

- **MAC accounting.** Independently recomputed: 802,816 / 114,688 / 114,688 / 802,816; MLP 4,358,144 each;
  layer 14,909,440; blocks 357,826,560 (**72.4402%**); `lm_head` 136,134,656 (**27.5598%**); whole 493,961,216.
  Target conversions 13.8045 / 27.6090 / 41.4135 / 55.2179% — all match the documents to the last digit.
- **Rank↔prune MAC pairing.** Attention: exact for every rung (r = 448 − 32h gives identical block MACs).
  MLP: within 768 MACs of 11.8 M (5.9×10⁻⁵ of a block, 2.6×10⁻⁶ of the model). This is a genuinely careful
  piece of engineering that most theses would get wrong.
- **OBS machinery.** Group saliency `tr(W_G (H⁻¹_GG)⁻¹ W_Gᵀ)` and compensation `−W_G (H⁻¹_GG)⁻¹ H⁻¹_GM`, with
  a Schur-complement downdate of `H⁻¹` — all correct, and the 1% damping is exactly SparseGPT's setting. I ran
  the two identities that are easiest to get silently wrong through the repo's own routine: `group_size=1`
  reproduces Hassibi & Stork Eq. (5) to **7×10⁻¹⁸**, and the downdated inverse matches a from-scratch
  `inv(H[keep][:,keep])` to **1.4×10⁻¹⁷** after three sequential group removals at `cond(H) = 10¹⁰`, with the
  greedy removal order identical. The downdate is exact, not an approximation.
- **Data separation.** `test` comes from the WikiText-2 *test* stream; `cov`/`diag`/`fitness` are disjoint
  windows of the train stream by a single permutation. Real separation, not a pretence.
- **Reproducibility.** `build_hash`/`search_hash`/`eval_hash`, per-run JSON with band, realised MACs, history,
  timings, versions. Better than what DarwinLM/EvoPress report.

---

## B. Literature provenance matrix

Legend for **Evidence strength**: **A** = statement is explicit in the paper, verifiable at the cited location;
**B** = implied by the paper's method/figures but not stated as a claim; **C** = our inference; **—** = no
direct support. Page numbers refer to the PDF page footers of the local copies.

| # | Decision / claim | Source | Location | What the source actually supports | Our adaptation | Strength | Remaining gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Layer-wise reconstruction objective `min ‖WX − ŴX‖²` | SVD-LLM (Wang, Zheng, Wan, Zhang; ICLR 2025, arXiv:2403.07378) | §3.1 Eq. (1), p. 3 | Compression loss is the Frobenius norm of the *output* difference on calibration activations | Used as the shared local objective for both operators | A | None — but it is a *local* objective and cannot by itself predict model KL |
| 2 | Same objective for structured pruning | DarwinLM (Tang, Sieberling, Kurtic, Shen, Alistarh; COLM 2026, arXiv:2502.07780) | §3.2 Eq. (3), p. 5 | `argmin ‖WX − Ŵ_{:,M}X‖²` subject to a mask constraint | Used verbatim | A | DarwinLM's mask `M` is chosen over the *pruned* set; our implementation differs in *how* it searches `M` (see #10) |
| 3 | OBS saliency for a structural group | DarwinLM | Eq. (4), p. 5 | `argmin_M Σ_i W_{i,M}(H⁻¹_{M,M})⁻¹ W_{i,M}ᵀ` — sum over rows = `tr(W_M (H⁻¹_MM)⁻¹ W_Mᵀ)` | Implemented as `sum(Wg ⊙ (Wg P⁻¹))` | A | DarwinLM evaluates this on the *original* `H⁻¹`; we re-evaluate on the downdated `H⁻¹` (#10) |
| 4 | OBS compensation update | DarwinLM | Eq. (5), p. 5 | `Δ = −W_{:,M}(H⁻¹_{MM})⁻¹H⁻¹_{M,:}` | Implemented literally | A | None |
| 5 | `H = XXᵀ` from calibration activations | DarwinLM §3.2; SparseGPT (Frantar & Alistarh, arXiv:2301.00774) | DarwinLM p. 5; SparseGPT §3 | Input Gram matrix is the layer-wise Hessian of the reconstruction problem | Implemented | A | Ours is **per input space** — and for `gate`/`up` the wrong space was used (C1) |
| 6 | 1% Hessian damping | SparseGPT | §4 ablation, p. 8 ("we choose 1% … dampening") | 1% of the mean diagonal; 0.001–0.1 all similar | `damp = 0.01` | A | None; damping values are not sensitive per SparseGPT |
| 7 | GQA: never prune K/V | DarwinLM | §3.2 "Granularity", p. 5 | For GQA models "we avoid pruning the K and V matrices"; heads are removed in the *repeated* K/V for compatibility | K/V dense; explicit query→KV map | A | Our explicit map replaces HF's `repeat_kv` for uneven groups; DarwinLM does not describe its mapping. Row equivalence was machine-verified (§E.6) |
| 8 | Prune whole query heads / whole MLP channels, jointly across matrices | DarwinLM | §3.2 + §A | One structure on the output matrix; matching rows on the other matrices; MLP dimensions in multiples of 32 | 64-column groups on `o`, matching `q` rows; 32-channel groups on `down`, matching `gate`/`up` rows | A | None |
| 9 | Whitening `H = SSᵀ`, `SVD(W S)`, `W' = U_r Σ_r V_rᵀ S⁻¹` | SVD-LLM | §3.1, p. 4, Thm 3.2 & Cor. 3.3 | Whitening makes the truncated loss equal the discarded singular values, hence truncating the smallest is optimal | Implemented (`whitened_svd_factors`) | A | One *factual* mismatch: docs say `A = UΣ^{1/2}`, `B = Σ^{1/2}VᵀS⁻¹`; code puts all scaling in `A` (M8) |
| 10 | Iterative vs one-shot group removal | *No direct source* | — | DarwinLM's Eq. (4)–(5) is written as a single joint choice over `M` | We remove one group at a time and downdate `H⁻¹` (SparseGPT/OBT style) | **C** | Must be stated as a deviation. Consequence: our rung-*k* mask is the greedy outcome, not the global argmin over subsets of size *k* |
| 11 | Whitening only, no sequential parameter update | SVD-LLM | §3.2, p. 5; ablation "SVD-LLM (W)", Tables 1–3 | The paper *does* isolate this variant for fair comparison against non-fine-tuned baselines. (W) is worse than full and can be catastrophic: LLaMA-2-7B 10.10 vs 7.73 PPL; LLaMA-30B 22.71 vs 5.14–5.63 (20% ratio) | Our operator is exactly (W) | A (for existence of the variant) | **No literature support for calling (W) "the" SVD operator** when OBS is at full strength (H2) |
| 12 | Compensated SVD without fine-tuning exists | SVD-Surgeon (Safari & Hutter, arXiv:2606.23568) | §1, §3.1–3.6 | OBS applied in the singular-value basis; closed-form repair of retained singular values; **training-free**, layered on SVD-LLM | Not used | A | Answers "we cannot afford SVD-LLM's update": you can get compensation with zero training |
| 13 | Output-side curvature matters for low-rank | OBD-LLM (Li, Lee, Yin, Panda, arXiv:2604.00821) | §1; Fig. 1 | Bi-directional (input+output) whitening "achieves much better decomposition", ~20–40% better than SVD-LLM | Not used; `G = I` | A | Ours is a shared limitation for both operators, not a bias, but must be declared (M1) |
| 14 | Budget-neutral level-switch mutation, `(1+λ)` elitism | EvoPress (Sieberling, Kuznedelev, Kurtic, Alistarh; ICML 2025, PMLR 267) | §3, Algorithm 1, p. 4 | Raise one unit, lower another with a matching step size; elitist `(1+λ)`; **multi-step selection** with growing token budgets | Mutation adopted; multi-step selection **not** adopted | A | Theorem 3.1 requires *linear* fitness and uniform step sizes; our fitness is KL and our ladder is architecture-aware, so the guarantee does not transfer (C3) |
| 15 | Search over per-layer levels under a global constraint is SOTA | EvoPress §3; DarwinLM §3.2–3.3 | as above | Non-uniform allocation beats uniform and error-monotone allocation | Adopted | A | Both search *levels inside one operator family*; that is precisely our gap |
| 16 | Global divergence beats local metrics as a search objective | OPTISHEAR (Liu, He, Wu, Song, arXiv:2502.10735) | §3.2 | Defines a global divergence objective rather than per-layer reconstruction error, and argues it is both cheaper and better aligned | We use model-level KL as fitness | A | Our *diagnostic* (and D9 prior) still uses the local proxy; OPTISHEAR is direct evidence that this is the wrong signal (H1) |
| 17 | Hybrid compression is *hand-assigned* | SPQ (Yao & Gultepe, LREC 2026, pp. 6185–6195); LoRAP (Li, Tang, Zhang, arXiv:2404.09695) | SPQ abstract; LoRAP abstract & §1 | SPQ: pruning on MLP, SVD on attention, + quantization, fixed. LoRAP: input-activation-weighted SVD on MHA, gradient-free channel pruning on FFN, fixed, plus a low-rank-degree-based parameter split | Our "fixed rule" baseline is exactly this literature's design | A | This is the backbone of our motivation and it is well supported |
| 18 | Per-matrix operator *selection* already exists | LS-PRISM (Tao et al., *Neural Networks* 192:107909, 2025) | abstract (web-verified) | "Dynamically applies low-rank approximation to selected matrices within each model layer … retaining approximations that improve performance and leaving others unaltered"; unstructured sparsity elsewhere; optional LoRA | Not cited anywhere in our documents | A (abstract) | **Gap 1 must be narrowed**: the novelty is *search*, *structural* operators, *block* granularity, *MAC* budget — not "selection" per se |
| 19 | Per-matrix/层 rank allocation is solved | SVD-LLM V2 (Wang et al.); ASVD (Yuan et al., arXiv:2312.05821) §4.4; HiSVD; Duo-SVD | SVD-LLM V2 abstract; ASVD §4.4 | Unique compression ratio per matrix from theoretical truncation loss; ASVD+ sensitivity-based rank search | Not claimed as ours | A | Confirms Gap 2's framing ("allocation within a modality") is correct |
| 20 | "≈30% is the practical SVD limit" | ASVD | abstract; §1 ("compression of model size 10%-30%") | ASVD *demonstrates* 10–30% **model-size** compression; it does not assert a ceiling | Repeated in Ch. 2 as a limit | **—** (misuse) | SVD-LLM reports 20–80% ratios. The sentence must be re-grounded (M7) |
| 21 | OBS closed-form optimality | Hassibi & Stork, "Second order derivatives for network pruning: Optimal Brain Surgeon", NIPS 5 (1992/1993) | web-verified proceedings record | Full inverse Hessian gives saliency and closed-form repair for *scalar* parameter deletion at a loss minimum | Used for the *layer-wise reconstruction* problem, grouped (via DarwinLM) | A (for OBS itself) | Not "second-order in the model loss" — it is second-order in the reconstruction proxy; the phrase must be qualified (M1) |
| 22 | Optimal BERT Surgeon: layer-wise OBS for transformers | Kurtic et al., arXiv:2203.07259 | cited by DarwinLM p. 5 | Reduces OBS to a layer-wise problem for LLM-scale pruning | Indirect (via DarwinLM) | A (secondary) | PDF not in the local corpus; venue not verified here |

**Sources in the folder used only as context, not as support for any decision:** GPTQ, SparseGPT (except
damping), SlimGPT, Movement Pruning, Minitron, shearedLLaMA, Flextron, LoRAPrune, Evol-KV, HAMP, HAPE,
Adapt-pruner, LLM-Sieve, "Pruning vs Training", and the vision-language/survey PDFs. None of them changes the
argument; Flextron and LLM-Sieve are relevant as *single-family* search precedents.

---

## C. Methodological decision audit

| # | Decision (document) | Classification | Why |
| --- | --- | --- | --- |
| D1 | OBS group pruning with `tr(W_G(H⁻¹_GG)⁻¹W_Gᵀ)` and closed-form compensation | **Literature-supported** | DarwinLM Eq. (4)–(5) verbatim; verified numerically |
| D2 | Whitened SVD `W' = U_rΣ_rV_rᵀS⁻¹` | **Literature-supported** | SVD-LLM §3.1, Thm 3.2 |
| D3 | SVD scope = q/o + gate/up/down, K/V dense | **Literature-inspired adaptation** | SVD-LLM compresses linear layers generally; the K/V exclusion is DarwinLM's GQA argument applied to a different operator. Defensible, but it is *our* composition |
| D4 | `G = I` (output curvature = identity) | **Literature-supported** (as a shared limitation) | Both DarwinLM and SVD-LLM minimise the same output-space-identity reconstruction loss; not our deviation. But OBD-LLM shows it is suboptimal |
| D5 | 1% damping of the Hessian diagonal | **Literature-supported (empirical)** | SparseGPT's ablation chooses exactly 1% |
| D6 | Counted-MAC convention (linear projections only, `lm_head` in, QKᵀ/AV out) | **Our own design choice** | No paper counts MACs this way; it is *defensible* because it is stated, exact, and length-invariant. Must never be described as total compute (the docs already say this correctly) |
| D7 | Whole-model 10/20/30% targets ⇒ 13.80/27.61/41.41% of target blocks | **Our own design choice, arithmetically verified** | Recomputed to the digit (§E.1). Comparable to ASVD/SVD-LLM ratios only because Δparams = ΔMACs for both operators (nice property, worth stating) |
| D8 | Architecture-aware ladder (1 head; 480 channels) with SVD ranks solved from prune rungs | **Our own design choice, empirically justified** | The exact MAC pairing is a real strength; it makes the operator comparison honest. Not in any paper |
| D9 | `(1+λ)` elitism, level-switch + independent operator switch | **Literature-inspired adaptation** | EvoPress Algorithm 1 + our operator bit. The addition is the thesis's mechanical core |
| D10 | Fitness = model-level KL on a held-out split | **Literature-supported** | EvoPress §3 and OPTISHEAR §3.2 both use global divergence |
| D11 | Training-free search (no backprop in the loop) | **Our own design choice** (defensible) | DarwinLM is training-*aware*; we are not. Defensible for budget reasons **only if** the same restriction is applied to both operators — which it is not, because OBS's compensation is free while SVD's is not (H2) |
| D12 | 48 block units (attention q+o; MLP g+u+d) | **Literature-inspired adaptation** | Matches DarwinLM's granularity; finer than LoRAP/SPQ (sub-layer) and coarser than per-matrix |
| D13 | Initial parent = uniform rung + lower local proxy error | **Unverified / currently harmful** | 2.865 vs 0.567 starting KL *measured* in the existing JSONs; the proxy itself is biased (H1) and the SVD error it prefers is broken (C1) |
| D14 | 0.5 pp budget band with greedy "repair" | **Our own design choice, contradictory in effect** | Preserves matched budgets, destroys the meaning of "uniform" (8/3/4 repairs *measured* in existing runs) → H4 |
| D15 | Test = first 40 windows of the WikiText-2 test stream | **Our own design choice, unverified** | It is a 20,480-token *prefix*; SE 0.0029 *measured*. Not wrong, but weaker than necessary |
| D16 | Zero-shot benchmarks, latency, LoRA recovery | **Deferred, consistent with scope** | Fine as long as Ch. 3 promises nothing already deferred |
| D17 | Qwen2.5-1.5B and SmolLM-1.7B as extensions | **Out of scope, adviser-gated** | Correctly flagged; do not let Ch. 2 imply them |
| D18 | "≈30% is the practical SVD limit" | **Potentially invalid** | Misreading of ASVD's demonstrated range (B#20) |
| D19 | `SVD-LLM V2 … operate within an SVD-specific decision space` (Ch. 2) | **Literature-supported** | V2's abstract says exactly this (per-matrix ratios from truncation loss) |
| D20 | Gap 1 as drafted ("frameworks … fail to evaluate whether automated search over operator identity …") | **Contradictory with the literature as it stands** | LS-PRISM does per-matrix operator selection (not search). Narrow the wording to "search" and cite it |

---

## D. Critical issues register

Ranked by consequence, not by ease of repair.

| ID | Issue | Severity | Evidence | Why it matters | Required action | Verification method | Proposal impact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **C1** | `gate_proj`/`up_proj` whitened and scored with the **attention-input** covariance (`layer_input` = `q_proj` input) instead of the MLP input | **Critical** | `database.py:224` takes `cov["L{layer}.layer_input"]`; `qwen.py:222` hooks `q_proj`. *Measured*: `tr H[q_in]=11.30` vs `tr H[gate_in]=368.11`; gate rung-1 error 0.39% in the wrong metric vs **4.26%** in the true one; block output error **34.5%** vs reported proxy **1.0%**; full-model KL at rung 1 = **1.663**, and **0.622** when the same rank is whitened with the correct covariance | Every MLP SVD candidate (24 blocks × 8 rungs) is built against the wrong activation distribution. All-SVD arm = PPL **327** (10%) / **298,139** (30%). Any "prune beats SVD" conclusion is an artefact | Add a fourth covariance space `mlp_input` (hook `gate_proj`, or `post_attention_layernorm`), use it for `gate`/`up` SVD **and** for their proxy; rebuild the DB; re-run every arm | Assert `tr(H_mlp)` ≈ 368 ± factor 2 for L00; block-output error for rung 1 within 3× of the stored proxy; add a regression test that recomputes the proxy from the true input covariance | Withdraw the 20-generation probe and the fixed-rule/hybrid comparison until rebuilt. Central claim currently unsupported |
| **C2** | Level-switch mutation is restricted to one block type, so per-type MAC totals are frozen at initialisation | **Critical** | `algorithm.py:278-296` (`_level_swap` samples `btype`, then raises and lowers *within* it). Within a type every rung step costs the same: attention 2·64·896 = 114,688 MACs (0.557 pp of the model for all 24 blocks), MLP 3·896·480 = 1,290,240 MACs (6.27 pp for all 24 blocks) | The chromosome is claimed to allocate across 48 blocks; it cannot move a single MAC between attention and MLP. Attention is **12.31%** of target-block MACs, so the operator lever is capped at that slice. RQ2's most interesting sub-question ("does the allocation shift the attention/MLP split?") is unanswerable | Add a second mutation: one rung up in type A, down in type B, with the repair step absorbing the leftover MACs; or allow arbitrary unit pairs with a MAC-band repair. Report the split as a free parameter | Re-run: does the search voluntarily move budget from MLP to attention? Compare realised per-type MACs across arms; the current code must show them constant | Upgrades the contribution from "within-type redistribution" to "joint allocation". Without it, the phrase "jointly selects operator identity and compression level across transformer blocks" overstates the method |
| **C3** | Fitness sample (8,192 tokens) too small for ~3,143 selections | **Critical** | *Measured* per-window KL sd = 0.0242 → SE(8,192 tok) = **0.0043** (3.3% of the 0.134 mean). Expected optimism of max-selection ≈ σ√(2 ln N) ≈ 0.015 for N≈10³ effective trials. *Measured* prize for the best attention-operator swap at the 10% budget: prune 0.0213 vs SVD 0.0141 → **0.0072** | The search can "improve" by twice the effect it is meant to detect. EvoPress's own guidance is ≈64K tokens; its multi-step selection exists precisely for this. We adopted its mutation but not its selection schedule | (i) raise fitness to ≥64K tokens (64 windows × 512 × 2, or 32×1024); (ii) implement successive-halving (4K → 16K → 64K) as in EvoPress Alg. 1; (iii) re-evaluate finalists on a large independent sample before ranking arms; (iv) report a bootstrap SE, not the 6.5e-6 round-off "noise floor" | Decisive test: rank 8 candidate allocations on two disjoint 8K subsets, compute Kendall τ. τ < 0.8 ⇒ fitness ranking is noise-dominated. Expect to fail today | Any "hybrid > baseline" claim is unsupportable at current power. This is the single highest-leverage methodological fix after C1 |
| **H1** | Local proxy sums **non-functional** errors for pruning (gate/up rows, q rows) | **High** | `database.py:249-253` weights `relative_output_error(gate, ·)` and `(up, ·)` by their MACs; those outputs are *not computed* in the pruned block, only `down`'s output matters. `database.py:325-328` does the same for `q` in attention | (a) the D9 initialisation prior is biased toward SVD; (b) the stored "local error" is not a local error, so any local-vs-global analysis (a CONTRACT ablation) is invalid; (c) the HANDOFF observation "the proxy prefers SVD" is explained by this bug plus C1 | Define the proxy as the **block-output** error only: for MLP, `‖(down−down_M)H_int‖`; for attention, the o-projection error with `H_o`. Store both variants and label them | Re-derive the proxy for rung 1 and compare with a real forward on the diag split; they should agree within the bf16 noise | Removes a sentence of "finding" from HANDOFF and fixes the initialisation prior |
| **H2** | OBS is at full strength; SVD is an ablated variant — asymmetric *method completeness* | **High** | B#11–13: SVD-LLM (W) can be catastrophic (LLaMA-30B 22.71 vs 5.14–5.63). SVD-Surgeon (training-free) and OBD-LLM (closed-form, training-free) are in the same folder | A panelist will ask "why is your SVD crippled?" The honest answer today is "because SVD-LLM's update is training-based" — which is **false** given SVD-Surgeon | Either implement SVD-Surgeon's singular-value OBS repair (no training, fits the training-free premise) or add a *documented* secondary experiment "whitened SVD with SVD-LLM sequential LoRA update" to bound the gap; state the choice in Ch. 3 | Compare PPL of (W) vs (W)+SVD-Surgeon at one budget. If the gap closes, the operator must be upgraded before any conclusion | Converts the weakest defence answer into a strength ("both operators get their best training-free form") |
| **H3** | Initialisation dominates the result | **High** | *Measured* (existing JSONs): proxy-init starts at KL 2.865; fixed-rule init starts at 0.567; after 20 generations, 1.327 vs 0.493. Default config still `uniform_operator_rule: "proxy"` | The arm called "EvoHybrid" is crippled by its init in the default configuration; "hybrid beats fixed rule" becomes a statement about starting points | Randomise the initial allocation (EvoPress samples uniformly); or run ≥3 inits per seed and report the distribution; or fix the init to the *repaired* proxy after H1 is fixed | Variance across inits vs variance across seeds; if init variance ≫ seed variance, restarts are mandatory | Changes what "EvoHybrid" means. Must be settled before the grid, or the grid is wasted |
| **H4** | The "uniform" arm is neither uniform nor operator-neutral | **High** | `baselines_t010.json`: `operator_mix = {svd: 48}`; the initial snap at ρ=0.1875 is 2.06 pp short of the 10% target, and the repair closes it by moving **8 of 24 MLP blocks up a full rung** (0.261 pp each) — so 8 blocks sit at 19.7% block reduction and 16 at 9.87%. At 30% the snap needs 4 repairs. `algorithm.py:230-266` | It conflates "uniform level" with "all-SVD-because-proxy", and it is not uniform even in level. It is currently the worst arm by three orders of magnitude (PPL 327 / 298,139) — an obviously broken comparator in the table a panel will read first | Define uniform explicitly (level-only, operator held at the fixed rule, *and* an all-OBS variant); report `allocation_repairs` and the rung histogram; name the row "uniform level (repaired)" | By construction: print the per-block rung histogram for the uniform arm and check it has more than one distinct rung | A broken-looking baseline invites the panel to distrust the whole table |
| **H5** | No matched-realised-MAC protocol; the 0.5 pp band can exceed the effect | **High** | Band width = 2.47 M MACs = 0.50 pp of the model at every target. Existing arms happened to land within 2×10⁻⁵ (luck: they sit at the ceiling) | At 10% target, the band is ±2.5% *relative* compression. KL is monotone in compression; a 2.5% relative difference can be larger than the operator effect | Add an explicit equalisation: for each finalist, choose the nearest in-band allocation with realised MACs within ±0.05 pp *of each other*, or report KL-vs-realised-MAC curves and compare by interpolation | Post-hoc check: regression of KL on realised MACs across the existing runs; if the slope × 0.5 pp > the arm gap, matching is not good enough | Without this, no arm comparison is safe, even after C1–C3 |
| **H6** | Strategy-level results exist only for 10% and 30%, 1 seed, and with a broken SVD | **High** | `outputs/results/hybrid_t010_s0.json`, `hybrid_t030_s0.json` | Anything written from these numbers is provisional at best | Re-run after C1/H1; ≥3 seeds; report spread | `experiments.py` grid; verify `search_hash`/`build_hash` equality across arms | Replaces all current numbers in Ch. 3/4 |
| **M1** | "Second-order" and `G = I` are under-qualified | Medium | A#21, B#13 | Both operators are second-order in the *layer-wise reconstruction* loss, not in the model loss; OBD-LLM shows output curvature is worth 20–40% in low-rank compression | Write: "second-order in the layer-wise reconstruction objective, with output-space metric G = I — the same approximation DarwinLM and SVD-LLM make; loss-aware curvature (KFAC, OBD-LLM) is out of scope and would apply to both operators" | Literature cross-check (done) | Removes the easiest "you claim second-order optimality" attack |
| **M2** | Iterative vs one-shot group OBS is undocumented | Medium | A#10; `database.py:92-131` | A reader comparing to DarwinLM Eq. (4) will see a different algorithm; the rung-*k* mask is greedy, not globally optimal | One paragraph in Ch. 3 with the equation for the downdate and the statement "greedy; not the global argmin over subsets" | Unit test already covers the joint-vs-LS equivalence for one group; add the downdate equivalence test | Pre-empts "your mask is not optimal" |
| **M3** | KL numerator/denominator mismatch | Medium | `evaluate.py:48-55`: KL summed over all `T` positions, divided by `T−1`; PPL uses `T−1` | 1/512 overstatement of KL per window (0.2% at 40 windows); makes "KL and PPL on the same tokens" slightly untrue | Drop the last position from the KL sum, or divide by the same count | Assert `n_kl_tokens == n_ppl_tokens` | Trivial but a reviewer with the code will notice |
| **M4** | `noise_floor` is float round-off, not statistical uncertainty | Medium | `qwen.py:562`, `562` → 6.48×10⁻⁶ in `baselines_t010.json` | Reporting it as a "noise floor" invites "differences below 6e-6 are noise" — the real SE is 700× larger | Rename to `dense_roundoff`; report a bootstrap SE over windows | Compute both; they differ by ~3 orders of magnitude | Prevents a wrong statistical claim in Ch. 3 |
| **M5** | Test = first 40 windows (a prefix) of the test stream | Medium | `qwen.py:109` `idx_test = np.arange(n_test)` | 20,480 of ~245,000 available test tokens; SE 0.0029; a prefix is not a random sample | Use all test windows for the finalists (12× cost, seconds per arm) | Compare prefix vs full-stream KL on one arm | Strengthens the primary metric for free |
| **M6** | Fitness context 256 vs test context 512 | Medium | `qwen05_probe.json`: `fitness.context_len 256`, `evaluation.test.context_len 512` | The search never sees long-context degradation, yet the claim is about 512 | Either align (fitness 512) or report the sensitivity | Two searches at 256/512; compare selected allocations | Minor, but a free confound to remove |
| **M7** | "≈30% practical SVD limit" | Medium | B#20 | False as a limit; ASVD says *demonstrates* 10–30% *size* compression; SVD-LLM runs to 80% | Rewrite: "ASVD, the strongest training-free baseline before SVD-LLM, reports 10–30% model-size compression; SVD-LLM extends this to 20–80% at a quality cost. We therefore choose 10/20/30% whole-model MACs as a *coverage* choice, not a limit" | Literature | Removes a citation misuse |
| **M8** | Documented factor split ≠ code | Medium | `CONTRACT`/AGENTS say `A = UΣ^{1/2}`, `B = Σ^{1/2}VᵀS⁻¹`; `database.py:148` returns `U*S` and `VᵀL⁻¹` | Mathematically equivalent, numerically worse (all dynamic range in `A`, and `B` carries `L⁻¹`); bf16 storage of an ill-conditioned factor is a real risk (cond(H_o) = 3.1×10⁷ *measured*) | Restore the √Σ split, store `B` in fp32 if needed, or state the code as canonical | Recompute the rung-1 block error before/after the split | Low risk today (attention SVD is accurate: 0.014 KL) but it is the kind of thing that bites at 40% |
| **M9** | `Qwen2BlockCompressor` snapshots the "dense" modules at construction | Medium | `qwen.py:415-419`; *reproduced*: a second compressor over an already-compressed model raises `AttributeError: 'SVDLinear' object has no attribute 'weight'` | Any future code that builds two compressors (baselines + search in one process) silently corrupts the dense reference | Assert on construction that no block is compressed, or store deep copies of the original tensors | Add a test that constructs two compressors in sequence | Robustness; no current wrong result |
| **L1** | `ladder.svd.min_rank: 8` is never enforced | Low | `contract.py:247-250` clamps to `max(1, …)` | Dead config field | Wire it or delete it | — | — |
| **L2** | Citation-year inconsistencies in Ch. 2 | Low | `thesis_paper_proper.tex`: "Reda et al., 2024" (l.186, 267) vs "Reda et al., 2025" (l.335, 619); ZipLM 2023 vs Kurtić 2024 in Ch. 1 | A panel reads both | One year per source | — | — |
| **L3** | Equal-fitness children replace the parent | Low | `algorithm.py:395` uses `<=` | Tie drift on plateaus | Use `<` with the existing 1e-12 margin, or compare on the cached value | — | — |

---

## E. Mathematical verification report

Notation: `W ∈ R^{m×n}`, `X ∈ R^{n×N}` calibration inputs, `H = XXᵀ ∈ R^{n×n}`, `L` a lower-triangular
Cholesky factor, `M` a pruned index set, `G` a group inside `M`.

### E.1 MAC accounting — **verified exact**

Recomputed independently (`execute_code`, §Appendix S1):

| Quantity | Formula | Value | Document | Match |
| --- | --- | --- | --- | --- |
| q | 896·14·64 | 802,816 | 802,816 | ✓ |
| k = v | 896·2·64 | 114,688 | 114,688 | ✓ |
| o | 896·14·64 | 802,816 | 802,816 | ✓ |
| attention block | 2·896² + 2·896·128 | 1,835,008 | 1,835,008 | ✓ |
| gate = up = down | 896·4,864 | 4,358,144 | 4,358,144 | ✓ |
| MLP block | 3·896·4,864 | 13,074,432 | 13,074,432 | ✓ |
| layer | attn + mlp | 14,909,440 | 14,909,440 | ✓ |
| target blocks | 24·layer | 357,826,560 | 72.4402% | ✓ |
| `lm_head` | 151,936·896 | 136,134,656 | 27.5598% | ✓ |
| whole model | sum | 493,961,216 | 493,961,216 | ✓ |
| block reduction at 10/20/30/40% | `1 − (⌊(1−R)M⌋ − L)/T` | 13.8045 / 27.6090 / 41.4135 / 55.2179% | 13.80 / 27.61 / 41.41 / 55.22% | ✓ |

**Extra observation the documents do not make, and should.** For every operator in the database, a matrix
reduced to rank `r` costs `r(m+n)` MACs and stores `r(m+n)` parameters; removing a channel costs `mn` of each.
Therefore **ΔMACs = Δparams exactly** for this operator set. That is why our whole-model percentages are
numerically commensurable with ASVD's and SVD-LLM's *parameter* ratios — a useful sentence for Ch. 3, and one
that also bounds the claim: it holds only because biases and embeddings are excluded.

### E.2 OBS group saliency and compensation — **correct**

Objective: `min_Ŵ ‖(W−Ŵ)X‖²_F = tr((W−Ŵ)H(W−Ŵ)ᵀ)`, `H = XXᵀ`. This is the DarwinLM Eq. (3) objective with
output metric `G = I`. Expand around removing columns `M`:

```
W = [W_M  W_R],  H = [[H_MM  H_MR],[H_RM  H_RR]]
min over W'_R of tr((W_R − W'_R)H_RR(W_R − W'_R)ᵀ) + 2 tr((W_R − W'_R)H_RM W_Mᵀ) + const
⇒ W'_R = W_R − W_M (H⁻¹_MM)⁻¹ H⁻¹_MR            (DarwinLM Eq. 5, transposed)
⇒ residual = tr(W_M (H⁻¹_MM)⁻¹ W_Mᵀ)             (DarwinLM Eq. 4)
```

Code (`database.py:100-128`) computes `s = Σ Wg ⊙ (P⁻¹ Wgᵀ)` with `P = H⁻¹_GG` (equals
`tr(W_G P⁻¹ W_Gᵀ)`), then `Δ = −Wg P⁻¹ Q` with `Q = H⁻¹_G,M` (equals `−W_G(H⁻¹_GG)⁻¹H⁻¹_{G,M}`), then
`H⁻¹ ← H⁻¹_MM − QᵀP⁻¹Q`, the standard Schur downdate. **All three are correct**, and the repository's own test
(`tests/…`, 35 passing) checks the snapshot against the least-squares refit to 1e-10.

**Executed fidelity checks (this audit, `docs/audit/probes/probe_0_obs_identities.py`).** Two of the
identities that are easiest to get silently wrong were run through the repo's own `obs_group_snapshots`, not
reimplemented:

| Check | Metric | Result |
| --- | --- | --- |
| `group_size=1` reproduces Hassibi & Stork Eq. (5) `δ = −H⁻¹e_qw_q/[H⁻¹]_qq` | max abs err | **6.9×10⁻¹⁸** (cond 1e10) / **2.8×10⁻¹⁷** (cond 10) |
| Greedy removal **order** vs a reference that re-inverts `H[keep][:,keep]` from scratch each step | identical sequence | **True** at all three removals |
| Downdated `H⁻¹` vs from-scratch `inv(H[keep][:,keep])`, after 3 sequential group removals | max abs err on the compensated weights | **1.4×10⁻¹⁷** (cond 1e10) / **4.5×10⁻¹⁷** (cond 10) |

The downdate is therefore *not* an approximation of "recompute at step 2" — it reproduces it to machine
precision even at a condition number of 10¹⁰, which is the regime the real `H_int` sits in. The saliency is
built from the diagonal of the **inverse**, not `1/H_qq`, so the classic OBS mis-implementation is also absent.
This is the strongest single verdict in the audit: **the OBS operator is faithful.**

**Two qualifications that must appear in the write-up:**

1. *Iterative, not one-shot.* DarwinLM Eq. (4)–(5) is stated as a joint choice of `M`. We choose one group at a
   time, re-derive `H⁻¹`, and repeat. The rung-*k* snapshot is therefore the outcome of a greedy sequence, **not**
   `argmin_{|M|=k} tr(W_M(H⁻¹_MM)⁻¹W_Mᵀ)`. This is better than one-shot in practice (it adapts), but it means the
   word "optimal" may not be applied to the mask.
2. *`G = I` is not our innovation and not our bias.* It is the shared objective of both source methods. It *is* an
   approximation to the model loss (OBD-LLM quantifies the loss: 20–40% better low-rank results from
   input+output whitening). Because it applies identically to both operators, the *comparison* is fair; the
   *absolute* quality of both operators is below the state of the art.

### E.3 Damping — **supported, not sensitive**

`H ← H + 0.01·mean(diag H)·I` (`database.py:45-50`). SparseGPT §4 states "we choose 1% (i.e. 0.01) dampening
… 0.001 to 0.1 appear to perform quite similar". This is the correct citation, and the 1% is not arbitrary.

### E.4 Whitened SVD — **formula correct, implementation wrong for `gate`/`up`**

The formula chain is right:

```
H = SSᵀ (Cholesky)  ⇒  (S⁻¹X)(S⁻¹X)ᵀ = I
‖WX − ŴX‖_F = ‖(W − Ŵ)S‖_F · ‖S⁻¹X‖-scaled  ⇒  optimal rank-r Ŵ = U_rΣ_rV_rᵀS⁻¹
```

and `database.py:143-148` returns `A = UΣ`, `B = VᵀS⁻¹` with `B` obtained by a right-side triangular solve —
correct orientation (`solve_triangular(L, Vt, left=False)` solves `X L = Vᵀ`). **Two defects:**

1. **Wrong `H` for `gate`/`up` (C1).** `build_mlp_block` uses `cov["L{layer}.layer_input"]`, which is hooked on
   `q_proj` (`qwen.py:222`) and is therefore the *post-`input_layernorm` attention input*. The MLP input is
   `post_attention_layernorm(h + attn(h))`. *Measured*: `tr H_qin = 11.30` vs `tr H_gate = 368.11` for L00;
   the same rank-682 factors score 0.39% against the wrong metric and **4.26%** against the right one; the
   executed block output differs by **34.5%**, while the stored proxy claims **1.0%**. `down_proj`, whose input
   space *is* hooked correctly, shows 1.79% against its own metric — so the fault is isolated to the two matrices
   fed by the MLP input, which is exactly what the diagnosis predicts. The dimension check
   (`H.shape == (W.shape[1],)*2`) passes because both spaces are 896-dimensional — a silent mismatch.
   *Measured counterfactual*: rebuilding all 24 MLP blocks at rung 1 with the correct covariance moves KL from
   **1.663 → 0.622**.
2. **`A` carries all the scaling (M8).** `A = UΣ` puts a dynamic range of `σ_max/σ_min` into one stored tensor and
   leaves `B = VᵀS⁻¹` with `cond(S⁻¹) = √cond(H)` (cond(H_o) = 3.1×10⁷ *measured* for L00). Both are stored in
   bf16. It is currently harmless for attention (KL 0.014 at rung 2) but is an avoidable numerical risk.
   The documents describe the √Σ split; the code does not implement it.

**Equivalence condition that should be a unit test:** with the correct `H`, the stored `proxy_error` for an SVD
entry must equal `Σ_{i>r} σ_i² / Σ_i σ_i²` of the whitened matrix to within bf16 noise. It does *not*, for the
MLP, because the standard is computed on a different `H` than the factorization.

### E.5 Rank ↔ MAC pairing — **correct**

Attention: prune with `h` heads removed costs `2(14−h)·64·896 + 2·896·128`; SVD at rank `r` costs
`2r(896+896) + 2·896·128`. Equal iff `r = 448 − 32h` — verified for all `h ∈ {1..12}` (identical to the digit).
MLP: equal iff `r = (13,074,432 − 2688k)/17,280 ≈ 756.6 − 0.1556k`; the clamped integer ranks differ from the
prune cost by ≤768 MACs (5.9×10⁻⁵ of a block). The formula `r = (1−f)mn/(m+n)` is the correct *parameter*
identity; equality with the *MAC* identity holds only because both are `r(m+n)`. **The documents conflate the
two derivations; state the MAC identity as primary.**

### E.6 Structural equivalence (attention) — **verified by the repository's own slow tests, mechanism reviewed**

`SearchedAttention.forward` (prune mode): builds `q` from the compact `q_proj`, builds `k`/`v` from the *dense*
`k_proj`/`v_proj`, applies HF's `apply_rotary_pos_emb`, updates the cache, then `key.index_select(1, kv_map)`
duplicates KV heads according to the *original* query→KV identity, and calls the installed
`eager_attention_forward`. This is exactly "remove the head's contribution to `o`, leave K/V intact" and matches
zeroing the corresponding `o` columns. The 13 real-checkpoint tests (skipped by default, run with
`EVOHYBRID_SLOW=1`) cover dense round-trip, uneven retained sets, prefill+decode cache equivalence at 1e-4.
**Caveat to keep in Ch. 3:** it is not the unmodified stock `Qwen2Attention.forward`, so `AGENTS.md`'s
"real HF forward" rule needs the adviser's reading (already flagged in HANDOFF §Open decisions 1).

### E.7 Diagnostics — **two estimators that are not what they are named**

1. `relative_output_error` (`database.py:151-156`) is the correct `H`-weighted relative error *for a matrix
   whose output is used*. For `gate`/`up`/`q` under structured removal the output is **not used** (H1), so the
   quantity is not a functional error.
2. `KLFitness.noise_floor` (`qwen.py:562`) is dense-vs-dense KL ≈ 6.5×10⁻⁶ — round-off, not sampling
   uncertainty. The sampling SE is 0.0043 (*measured*, §F.3).

### E.8 Required unit tests (each cheap, each closes a class of error)

| Test | Assertion | Status |
| --- | --- | --- |
| Group saliency = LS refit error | `s_G == ‖W_R − W'_R‖²_H` for one group | **Exists** (passes, 1e-10) |
| Compensation = LS refit | snapshot columns equal `W_M + W_G(H⁻¹_GG)⁻¹H⁻¹_GM` | **Exists** |
| **Scalar reduction + downdate identity** | `group_size=1` ≡ Eq. (5); downdated `H⁻¹` ≡ `inv(H[keep][:,keep])` after 3 removals, same greedy order | **Executed by this audit — passes at 1e-17, cond 1e10** (`probe_0_obs_identities.py`) |
| Coupled MLP removal ≡ zeroed `down` columns | compact block ≡ dense with removed columns zeroed | **Exists** |
| Whitened SVD residual = discarded σ | `‖(W−W_r)L‖² = Σ_{i>r}σ_i²` **using the same `H` as the factorization** | **Exists in spirit, but evaluated on the wrong `H` for `gate`/`up` — that is why C1 survived it** |
| **Covariance-space identity** | for each SVD entry, the `H` used to build it has `tr H` within 2× of the `H` recomputed from the true module input | **Missing — add it** |
| **Proxy vs executed block error** | for every rung ≥1, executed block-output error ≤ 3× stored proxy | **Missing — add it (catches C1 and H1)** |
| MAC accounting, block and whole | constants match `contract.py` | **Exists** |
| Budget band never violated | 10,000 random mutations stay in band | **Exists** |

---

## F. Experimental feasibility report

### F.1 Measured (from the existing artefacts and my probes)

| Quantity | Value | Source |
| --- | --- | --- |
| Database build (48 blocks, full ladder) | 455 s, 3.951 GB | `HANDOFF.md`, `profile_10gen.json` |
| Fitness evaluation | 0.925 s median | `outputs/runtime/profile_10gen.json` |
| Peak VRAM (search) | 5.73 GB / 8 GB | same |
| Predicted 200-generation search | 0.82 h | same |
| Realised runs | 200 gens, 3,143–3,191 unique evals, 1 seed | `hybrid_t010_s0.json`, `hybrid_t030_s0.json` |
| Fast test suite | 35 passed, 13 skipped | `pytest tests -q` (this session) |
| My probe cost | ~2–3 min per full-model diagnostic (load + 24-layer apply + 8×256-token eval) | this session |

### F.2 Estimates (not measured — label them as such)

- Full grid as configured: 7 arms × 3 targets × 3 seeds × 0.82 h ≈ **52 h** of search, plus 63 test evaluations
  (~1 min each) ≈ **~55–60 h**, not 144–240 h. The 144–240 h figure appears to include rebuilds and retries.
  **Action:** re-derive and state the number; a panel will notice a 3× discrepancy.
- 40% budget: the ladder envelope is `max_whole_reduction = 0.5433` (*measured* from the manifest), so 40% is
  reachable — but only with attention ≥ 6 heads removed *and* MLP ≥ 1920 channels on average. The band repair
  must be checked at 40% explicitly.
  **Correction (2026-12-13, F6):** `max_whole_reduction` is a fraction of the **whole model** (saved /
  `whole_model`), not of the target blocks — do not compare it with `target_block_reduction`, which is the
  larger block-level requirement implied by a whole-model target. In consistent units: the old ladder's
  ceiling was 54.33 % whole-model and the seven-step ladder's is 50.57 % (0.5B) / 59.56 % (1.5B); a 40 %
  whole-model target needs 55.22 % block reduction at 0.5B, and the maxed seven-step ladder already yields
  43.88 % whole-model with attention untouched. **40 % is therefore reachable, not infeasible** — the reason
  it was dropped (C69) is that at 0.5B it consumes ~86 % of the MLP ladder depth and pins attention at its
  floor, leaving the allocation space the thesis measures almost no freedom. The band-repair check at 55.22 %
  is consequently not run.
- Raising the fitness sample to 64K tokens multiplies eval time by ~3.6–8× (prefill-dominated), i.e.
  ~3–7 s/eval and ~3–7 h per 200-generation run, ~100–180 h for the grid. **That is the real feasibility
  question, and it is answerable now**: measure one 64K-token eval before committing.

### F.3 Statistical power (measured)

| Quantity | Value |
| --- | --- |
| Per-window KL sd (fitness windows, 256 tok) | 0.0242 |
| SE of the 8,192-token fitness estimate | **0.0043** (3.3% of the 0.134 mean) |
| SE of the 20,480-token test estimate | 0.0029 |
| Expected max-selection optimism (N≈10³ effective trials) | ≈ 0.015 nats/token |
| Measured prize: attention prune vs SVD, rung 2 (12.5% block reduction) | 0.0213 → 0.0141 = **0.0072** |
| Measured prize: attention prune vs SVD, rung 4 (25%) | 0.4131 → 0.0250 = **0.388** |

**This is the most consequential number in the audit.** The operator-choice effect at shallow compression is
*smaller than the search noise*, and it grows by two orders of magnitude by 25% attention reduction. The thesis
therefore has a predicted effect-size profile: near-zero at the 10% budget, large at 30–40%. Experiments must be
designed around that, not spread evenly across budgets.

### F.4 Memory risks

- `KLFitness` caches float32 log-softmax (`qwen.py:560`) then casts to fp16 and moves it to CPU: transient
  **622 MB on GPU per 4×256 batch**, ~2.5 GB on CPU for 32 windows. 64K-token fitness with 512-token windows
  doubles the transient to ~1.2 GB and the cache to ~5 GB RAM. Fits 8 GB/32 GB, but only just; cache in fp16
  **and** chunk the log-softmax, or store only `log p` at the target token plus the partition (the KL needs the
  full row, so fp16 caching is the real lever).
- `db.preload("cpu")` holds the entire 3.95 GB payload in RAM. Fine at 32 GB; the 40% ladder does not change it.

---

## G. Research-gap and novelty assessment

### G.1 What has already been done (and must be acknowledged)

| Work | What it already covers |
| --- | --- |
| SPQ (LREC 2026) | SVD on attention + pruning on MLP + quantization, at matched compression; hand-assigned; beats single-operator |
| LoRAP (2024) | Input-activation-weighted SVD on MHA, gradient-free channel pruning on FFN, **plus a parameter-allocation scheme** based on low-rank degree |
| LS-PRISM (*Neural Networks* 2025) | **Layer-selective operator choice**: low-rank on selected matrices, unstructured sparsity on the rest, dynamic ranks, optional LoRA |
| LPAF (2023) | Sequential prune → factorize |
| LoSparse (ICML 2023), OATS (ICLR 2025), ARMOR (ICLR 2026), Global-Rank-and-Sparsity (2025) | Composite low-rank + sparse *within* a matrix, with global optimisation |
| SVD-LLM (ICLR 2025) / V2, ASVD, OBD-LLM, SVD-Surgeon, HiSVD, Duo-SVD | Whitening, per-matrix rank allocation, loss-aware curvature, training-free singular-value OBS |
| EvoPress (ICML 2025), DarwinLM (COLM 2026), ZipLM (NeurIPS 2023), OPTISHEAR (2025), LLM-Sieve | Evolutionary / global allocation of levels **inside one operator family** |

### G.2 What remains genuinely open

> No published work treats the choice between two **structurally different, MAC-reducing** operators — OBS
> structured pruning of whole heads/channels vs whitened low-rank factorization — as a **discrete per-block
> search variable** under an **exact whole-model counted-MAC budget**, scored by **model-level KL**, at
> attention/MLP block granularity.

Every qualifier is load-bearing:
- *structural* excludes LS-PRISM (unstructured) and ARMOR/OATS/LoSparse (composite within a matrix);
- *per-block* excludes per-matrix rank allocation (SVD-LLM V2, HiSVD, Duo-SVD) and sub-layer rules (SPQ, LoRAP);
- *search variable* excludes LS-PRISM's greedy retain/discard rule;
- *MAC budget* excludes parameter-budget and size-budget formulations (all of the above);
- *model-level KL* excludes error-monotone allocation (EvoPress's target).

### G.3 What we may claim

1. A **MAC-exact hybrid candidate database** in which two operators are compared at *identical* executed cost
   (verified to ≤5.9×10⁻⁵ of a block) — an engineering contribution, honestly small but real.
2. A **training-free evolutionary search over operator identity** at block granularity under a hard whole-model
   MAC budget.
3. An **empirical map** of where each operator wins as a function of block type, depth and budget — *provided*
   C1 is fixed and the map is reported with uncertainty.
4. A **calibrated negative/positive result**: whether the literature's hand rule (attention-SVD / MLP-prune) is
   what the search rediscovers. This is a genuine scientific question and CONTRACT §III.B already lists it.

### G.4 What must be removed or narrowed

| Location | Current claim | Problem | Replace with |
| --- | --- | --- | --- |
| Ch. 2 Gap 1 | frameworks "fail to evaluate whether an automated search over operator identity …" | LS-PRISM does operator selection (not search) | "…fail to *search* over operator identity; selection, where it exists (LS-PRISM), is greedy, unstructured and parameter-budgeted" |
| Ch. 2 Gap 3 | "limited controlled evidence … under matched MAC reductions" | True, but SPQ/LoRAP give indirect evidence and must be named as such | Add "the indirect evidence in SPQ and LoRAP favours attention-SVD/MLP-prune, but neither isolates the operator under a matched budget" |
| Ch. 2 "moderate compression regimes wherein low-rank decomposition remains structurally viable (ASVD)" | implies a 30% ceiling | ASVD demonstrates 10–30%; SVD-LLM runs to 80% | "we choose 10/20/30% for coverage; the operator gap widens with depth (measured)" |
| HANDOFF §Observations | "the local proxy ranking is a poor global prior" | artefact of C1 + H1 | delete until re-measured |
| Any "prune dominates SVD" statement | from `baselines_t010/t030` | SVD arm broken | withdraw |
| CONTRACT §VIII.B "Evolutionary operator allocation" | "jointly selects … across transformer blocks" | the mutation cannot move budget between types | keep after C2 is fixed; otherwise say "within-type level reallocation plus operator choice" |

---

## H. Proposal-defence question bank

Format: **Q** (as a panelist would ask) → *why they ask* → **strongest available answer** → *evidence* →
**what is still needed**. Answers marked ⚠ are currently weak.

**1. Motivation and gap**

1. **Q: "SPQ and LoRAP already combine SVD and pruning. What is new?"** → *They suspect a re-run of a known recipe.*
   **A:** They assign by architecture and never test the assignment; we make the operator a search variable at
   block granularity under an exact counted-MAC budget, and we report the allocation the search finds.
   *Evidence:* SPQ abstract (fixed per-mechanism), LoRAP abstract. **Needed:** the LS-PRISM distinction in
   writing, or the panel will find it themselves.
2. **Q: "LS-PRISM selects operators per layer. How is that not your contribution?"** → *Direct hit.*
   **A:** ⚠ It selects *low-rank vs unstructured sparsity* (no MAC reduction from sparsity), per matrix, by a
   greedy retain-if-it-helps rule, under a parameter budget. We search *structural* operators, per block,
   under an exact MAC budget, scored by model KL. **Needed:** a one-paragraph related-work entry and a table row.
3. **Q: "Why would per-block operator choice matter at all if attention is only 12% of the compute?"** →
   *They have done the arithmetic.* **A:** ⚠ At the 10% budget it may not: measured attention prune-vs-SVD gap is
   0.007 KL at rung 2. At rung 4 it is 0.39. The thesis's effect is budget-dependent, and 30–40% is where it
   lives. **Needed:** state the predicted effect-size profile and test at 30–40%.
4. **Q: "What if the search just rediscovers attention-SVD/MLP-prune?"** → *The likely outcome.*
   **A:** That is a result: it would be the first controlled, budget-matched evidence that the hand rule is
   near-optimal, plus a per-block map of the exceptions. CONTRACT already lists it as an ablation.
   **Needed:** commit to reporting it as a finding, not as a failure.

**2. Literature**

5. **Q: "DarwinLM and EvoPress already do evolutionary allocation. Why not just use them?"**
   **A:** Both restrict the search space to one operator family *by construction*; EvoPress's Theorem 3.1 even
   assumes uniform step sizes and linear fitness. Our question is what happens when the family is a search
   variable. *Evidence:* EvoPress §3, Alg. 1, Thm 3.1. **Needed:** an explicit statement that the theorem does not
   cover our setting (it doesn't).
6. **Q: "Is your SVD the state of the art?"** → **A:** ⚠ No. It is SVD-LLM's whitening-only ablation. SVD-Surgeon
   and OBD-LLM (both training-free) are better. *Needed:* either upgrade or bound the gap empirically (H2).

**3. OBS**

7. **Q: "Is your pruning really OBS?"** **A:** Yes in the layer-wise sense of DarwinLM Eq. (3)–(5): saliency
   `tr(W_G(H⁻¹_GG)⁻¹W_Gᵀ)`, closed-form `−W_G(H⁻¹_GG)⁻¹H⁻¹_GM`, iterative downdate. We are second-order in the
   *reconstruction* loss, not in the model loss. **Needed:** say "layer-wise", say "greedy".
8. **Q: "What does the second-order machinery actually buy?"** **A:** *Measured* at 9.87% MLP reduction:
   OBS+compensation 0.158 KL, OBS-selected without compensation 0.327, random channels 0.641. Both the selection
   and the compensation are worth ~2×. **Needed:** nothing — this is the strongest number in the thesis.
9. **Q: "Is 1% damping arbitrary?"** **A:** It is SparseGPT's chosen value, with a published ablation showing
   0.001–0.1 are equivalent. **Needed:** cite it.

**4. SVD**

10. **Q: "Why no sequential parameter update?"** **A:** ⚠ Because it needs fine-tuning, which the training-free
    premise excludes — but SVD-Surgeon shows compensation without training is possible. **Needed:** the upgrade or
    the bounding experiment.
11. **Q: "Your SVD gets PPL 327. Is that a fair operator?"** **A:** ⚠ Currently indefensible; it is a bug (C1),
    not a property of the operator. **Needed:** rebuild, re-run, and delete the old numbers.
12. **Q: "Whitening is input-only. Isn't that known to be suboptimal?"** **A:** Yes — OBD-LLM quantifies it
    (20–40%). It applies equally to both operators and matches both source methods, so the comparison is
    unaffected; the absolute quality is not SOTA. **Needed:** one sentence + a reference.

**5. Mathematics**

13. **Q: "Show that the compensation is the least-squares refit."** **A:** Derivation in §E.2; the repository test
    asserts equality to 1e-10.
14. **Q: "Show that the whitened-SVD error equals the discarded singular values."** **A:** SVD-LLM Thm 3.2 /
    Cor. 3.3; the repository test asserts it — **but it is evaluated on the same `H` used for the factorization**,
    which is why C1 slipped through. **Needed:** a test against the *true* module input.
15. **Q: "Is your mask optimal?"** **A:** No; it is greedy with re-estimated curvature. Say so (M2).

**6. Fairness and MAC accounting**

16. **Q: "Are the operators compared at equal cost?"** **A:** Yes — exact for attention, ≤5.9×10⁻⁵ of a block for
    MLP; both store and execute `r(m+n)`.
17. **Q: "Are the arms at equal realised MACs?"** **A:** In the existing runs, to 2×10⁻⁵ of the model; the band is
    0.5 pp, so this is luck, not protocol. **Needed:** H5.
18. **Q: "Does `lm_head` belong in the budget?"** **A:** It is 27.56% of counted MACs and is not compressible, so
    including it makes the whole-model number honest and forces the 13.80/27.61/41.41% block conversions. It is a
    *defined* accounting, never total inference cost — the documents say so correctly.

**7. Evolutionary optimisation**

19. **Q: "Is `(1+λ)` with λ=16 and 200 generations justified?"** **A:** ⚠ λ=16 and 200 are inherited from
    DarwinLM/EvoPress practice; no convergence analysis exists for our setting, and EvoPress's guarantee does not
    apply (non-linear fitness, non-uniform ladders). The 20-generation probe shows large gains still available.
    **Needed:** a convergence curve per arm, and a plateau check.
20. **Q: "Why not dynamic programming over local errors?"** **A:** It is the *right* baseline for an additive
    objective and is cheap; EvoPress's central point is that additivity fails. Including it converts a weakness
    into a contribution. **Needed:** add it (CONTRACT already calls it "recommended").
21. **Q: "Your fitness is 8K tokens. Can you rank thousands of candidates on it?"** **A:** ⚠ No: SE 0.0043,
    expected optimism ~0.015, versus a 0.007 prize at 10%. **Needed:** C3.

**8. Data and evaluation**

22. **Q: "Is the test set truly held out?"** **A:** Yes — WikiText-2 test stream, never touched by build or search;
    `cov`/`diag`/`fitness` are disjoint train windows with recorded indices and checksums.
23. **Q: "Is WikiText-2 PPL comparable to the literature?"** **A:** ⚠ Only if the protocol is stated: 40
    non-overlapping 512-token windows, no cross-window context. ASVD/SVD-LLM use strided windows with maximum
    context. State ours and do not compare PPL across protocols without saying so.
24. **Q: "You report KL and PPL on the same tokens?"** **A:** Nearly — KL includes one extra position per window
    (M3). Fix it.

**9. Feasibility**

25. **Q: "Can you finish the grid on an 8 GB laptop GPU?"** **A:** Measured 0.925 s/eval, 5.73 GB peak, 0.82 h/run.
    A 7-arm × 3-target × 3-seed grid is ~55–60 h at the current 8K-token fitness; at 64K tokens it becomes
    ~100–180 h. **Needed:** decide the fitness size first; it is the schedule.

**10. Contributions and limitations**

26. **Q: "What is actually new?"** **A:** A MAC-exact hybrid database, a training-free search over operator
    identity, a block-level empirical map, and a controlled test of whether the field's hand rule survives search.
27. **Q: "What would falsify your thesis?"** **A:** A hybrid arm that is not better than the fixed rule at matched
    realised MACs with ≥3 seeds and non-overlapping confidence intervals — and the measured 20-generation gap
    (0.567 → 0.493 start-to-end from the fixed rule) suggests that is a live possibility. Say it first.

---

## I. Prioritised remediation roadmap

### Stage 1 — before the proposal defence (blocking; ~2–3 days)

Status column added 2026-12-12; details and evidence in §K.

| # | Task | Depends on | Output | Status |
| --- | --- | --- | --- | --- |
| 1.1 | **Fix C1**: add `mlp_input` covariance (hook `gate_proj`), use for `gate`/`up` SVD **and** proxy; rebuild the probe DB | — | New `build_hash`; assert `tr H_mlp` ≈ 368 for L00 | **Done** — code in `4ce5dac`, probe DB rebuilt (`build_hash 5f62dc21…`) |
| 1.2 | **Fix H1**: define the local proxy as the block-output error only; store `proxy_error_block` alongside the old value | 1.1 | Corrected `error_table()` | **Done** — executed block-output error for all 960 candidates (`a44b76e`) |
| 1.3 | Add the two missing tests (covariance-space identity; proxy vs executed block error) | 1.1 | Red test on the old DB, green on the new | **Done** — `test_covariance_space.py`, `test_block_error_proxy.py` |
| 1.4 | Re-run the operator-only ladder sweep (attention / MLP × prune / SVD × rungs 1,2,4) → the effect-size table in §F.3 | 1.1 | One CSV; becomes Table 4.x | **Done** — `outputs/results/operator_ladder_sweep.csv`; §K.2 |
| 1.5 | **Withdraw** the 20-generation probe and every prune-vs-SVD sentence in HANDOFF/Ch. 2–3 | 1.4 | Corrected prose | **Deferred** to the writing pass (deliberate: code-only pass) |
| 1.6 | Decide the initialisation rule (H3): random feasible init, or ≥3 inits per seed | — | `search.uniform_operator_rule` replaced by `init: {random, proxy, fixed}` | **Done in code, decided**: `search.init` + `search.init_restarts`; configs set to `random`, 3 restarts. Adviser-gated (M08) |
| 1.7 | Resolve the budget string 10/20/30 vs 20/30/40 in Ch. 1, Ch. 3 and CONTRACT | — | One string everywhere | **Deferred** to the writing pass |

### Stage 2 — before methodology freeze (~1 week)

| # | Task | Depends on | Output |
| --- | --- | --- | --- |
| 2.1 | **Fix C2**: cross-type rung mutation with band repair; report the attention/MLP split as a searched quantity | 1.1 | New `search_hash`; split variance across arms |
| 2.2 | **Fix C3**: fitness ≥64K tokens + EvoPress-style successive halving + finalist re-evaluation on a large independent sample; report bootstrap SE | 1.6 | Measured s/eval at 64K; power calculation |
| 2.3 | Implement the equalisation protocol (H5): finalists within ±0.05 pp of each other, or KL-vs-MAC curves | 2.2 | Comparison table with realised MACs |
| 2.4 | Redefine the uniform arm (H4): level-only × {fixed-rule operators, all-OBS}; report repairs | — | Baseline table that survives inspection |
| 2.5 | Decide H2: implement SVD-Surgeon's training-free singular-value repair, **or** run the bounding experiment (W) vs (W)+LoRA at one budget | 1.1 | Decision + evidence |
| 2.6 | M3/M4/M5/M6 fixes (KL token count, rename noise floor, full test stream, align contexts) | — | `eval_hash` bump |

### Stage 3 — before the full grid (~3–5 days)

| # | Task | Depends on | Output |
| --- | --- | --- | --- |
| 3.1 | One 64K-token evaluation timed → re-derive the grid cost and the 144–240 h claim | 2.2 | Corrected schedule |
| 3.2 | 40% feasibility check: band repair at 55.22% block reduction | 2.1 | Go/no-go on the fourth budget |
| 3.3 | Add the DP-over-local-errors baseline (cheap, theoretically matched to the additive objective) | 1.2 | One more row in the baseline table |
| 3.4 | Freeze `build_hash`/`search_hash`/`eval_hash`; archive the old numbers in `docs/audit/withdrawn/` | 1–2 | Frozen artefacts |

### Stage 4 — after the main results (optional)

| # | Task | Output |
| --- | --- | --- |
| 4.1 | M8: √Σ factor split + fp32 `B`; re-check rung-1 block error | Numerical robustness |
| 4.2 | Zero-shot subset (if approved), latency, checkpoint size | Supporting metrics |
| 4.3 | OBD-LLM-style output-side whitening as an ablation **applied to both operators** | Answers "why G = I" with data |
| 4.4 | Qwen2.5-1.5B reduced arm (adviser-gated) | Scaling claim |

---

## J. Updated methodology decision ledger

No decision is changed here; proposals are marked. "Adviser?" = needs sign-off because it touches the
contract's frozen items.

| ID | Current decision | Evidence | Status | Proposed action | Adviser? |
| --- | --- | --- | --- | --- | --- |
| M01 | Operators: OBS prune + whitened SVD | DarwinLM Eq. 3–5; SVD-LLM §3.1 | **Keep**, with SVD upgraded or bounded | Fix C1; decide H2 | No (implementation) |
| M02 | Curvature `G = I` | Both sources; OBD-LLM counter-evidence | Keep, requalify as "layer-wise, G = I" | Reword; optional 4.3 | **Yes** (wording of a frozen item) |
| M03 | MAC convention (linear only, `lm_head` in) | Our design; arithmetic verified | Keep | Fix the 144–240 h estimate; state ΔMAC = Δparam | No |
| M04 | Budgets 10/20/30 (+40 conditional) | Ch. 3 drafted on 10/20/30 | Keep | Resolve the Ch. 1 string (D1) | **Yes** (already flagged) |
| M05 | Ladder: 1 head; 480 channels; SVD ranks from prune MACs | Measured exactness | Keep | Rebuild after C1; check band at 40% | No |
| M06 | Search: `(1+λ)`, level-switch + operator switch | EvoPress Alg. 1 | **Change** | Add cross-type mutation (C2); randomise init (H3) | **Yes** (search strategy is frozen) |
| M07 | Fitness: model KL on a held-out split | EvoPress §3; OPTISHEAR §3.2 | **Change (size)** | ≥64K tokens + successive halving + finalist re-eval | **Yes** (evaluation protocol) |
| M08 | Initial parent = uniform + lower proxy error | Currently harmful (2.865 vs 0.567) | **Change** | Random feasible, or ≥3 inits | **Yes** |
| M09 | 0.5 pp band + repair | Verified; uniform broken | **Change** | ±0.05 pp equalisation or KL-vs-MAC curves | **Yes** (budget tolerance) |
| M10 | Test: 40 × 512-token prefix | SE 0.0029 | Improve | Full test stream for finalists | No |
| M11 | Data separation cov/diag/fitness/test | Verified disjoint | Keep | — | No |
| M12 | Training-free (no backprop in the loop) | Our choice | Keep **only if** applied to both operators | H2 decision | **Yes** |
| M13 | Baselines: dense, prune-only, SVD-only, fixed rule, fixed-operator, uniform, random | CONTRACT §III.A | Keep + amend | Redefine uniform (H4); add DP | No |
| M14 | ≥3 seeds | CONTRACT §III.D | Keep | Report paired bootstrap + Friedman per Ch. 3 | No |
| M15 | Primary model Qwen2.5-0.5B | Contract | Keep | — | No |
| M16 | Zero-shot / latency / LoRA recovery | Deferred | Keep deferred | Do not promise in Ch. 3 | No |
| M17 | "30% practical SVD limit" | Misread of ASVD | **Remove** | Rewrite per M7 | No |
| M18 | Gap 1 wording | LS-PRISM | **Narrow** | Rewrite per §G.4 | **Yes** (research gap) |

---

## K. Remediation status — Stage I (living tracker)

**Last updated:** 2026-12-12 · **Branch:** `1.5b` · **Scope of this pass: code base only.** Paper and HANDOFF
prose (tasks 1.5, 1.7) is queued for the writing pass and is *not* claimed as done. Append an entry here
whenever a task moves; do not delete the withdrawn numbers, mark them.

### K.1 What landed

| # | Change | Where | Evidence it can be re-run |
| --- | --- | --- | --- |
| 1.1 | `mlp_input` covariance space: `post_attention_layernorm` output, used for `gate`/`up` whitening and for their proxy | `adapters/qwen.py:195-272`, `database.py:233` | `tests/test_covariance_space.py` (4 tests; the slow one compares the collected Gram against a `post_attention_layernorm` hook and asserts `tr H_mlp / tr H_att > 5`) |
| 1.2 | `proxy_error_block`: executed block-output error `‖y_cand − y_dense‖_F / ‖y_dense‖_F` on `diag`, one block at a time, through the real HF forward; stored in `block_errors.json` (derived data, not in `build_hash`) | `database.py:measure_block_errors`, `adapters/base.py` | `python -m evohybrid.database annotate --config … --db …`; `python -m evohybrid.database info --db …` prints both tables |
| 1.2 | The operator prior (`_best_op`, used by the uniform proxy arm and the `proxy` init) reads `proxy_error_block` when it exists and falls back to the analytic proxy otherwise | `algorithm.py:_best_op` | `tests/test_block_error_proxy.py::test_best_op_*` |
| 1.3 | Two test classes: covariance-space identity, and stored-vs-fresh-forward agreement for the block error | `tests/test_covariance_space.py`, `tests/test_block_error_proxy.py` | `pytest tests -q` (64 pass) and `EVOHYBRID_SLOW=1 pytest tests -q` |
| 1.4 | Ladder sweep rewritten to emit a CSV and the attention prize per rung | `docs/audit/probes/probe_2_operator_ladder.py` | `outputs/results/operator_ladder_sweep.csv` |
| 1.6 | `search.init` ∈ {`uniform`, `proxy`, `fixed`, `random`} and `search.init_restarts`; random feasible starts use the same band repair; `init_restarts > 1` keeps the best start on fitness | `algorithm.py:random_allocation/init_chromosome/start_chromosome`, `config.py` | `tests/test_block_error_proxy.py::test_random_init_*`, `test_init_restarts_*` |

**Database rebuilt** (task 1.1's last step): `outputs/databases/qwen05_probe_v2`, `build_hash 5f62dc21…`,
3.951 GB written, 988 s build + 285 s block-error measurement on the RTX 4060. All 960 non-dense candidates
carry `proxy_error_block`. The old database (`build_hash 9a4d0c9e…`) is gone; every number measured against it
is withdrawn.

**Initialisation decision (H3, task 1.6).** The configs now say `search.init: "random"`,
`search.init_restarts: 3`: the search starts from a uniform random feasible allocation, drawn three times,
keeping the lowest-fitness draw. This removes the local proxy from the start of the search entirely (the audit's
measurement was 2.865 vs 0.567 starting KL). It is **adviser-gated** — M08 flags "initialisation" as frozen —
and it changes `search_hash`, so it must be declared in Ch. 3. Reverting is a two-key config change back to
`"init": "uniform"`. *Measured* start on the rebuilt database, 10% target, 32×256 fitness:
`random x3 -> 0.62568` (`outputs/results/init_random_smoke.json`, 2 generations only — a wiring check, not a
result). The old proxy start on the broken database was 2.865.

### K.2 Operator ladder after C1 — replaces the Appendix's S2

All 24 layers of one block type at one rung, one operator; KL to the dense model on `test` windows
`[0:8] × 256` = 2,048 tokens (the audit's S2 protocol, so the two tables are directly comparable).
`build_hash 5f62dc21…`; source `outputs/results/operator_ladder_sweep.csv` (regenerate with
`probe_2_operator_ladder.py`; `outputs/` is gitignored, so the CSV is an artefact of the run, not a
tracked file).

| scope | operator | rung | KL | whole-model realised | target-block realised |
| --- | --- | --- | --- | --- | --- |
| attention | prune | 1 | 0.01080 | 0.56% | 0.77% |
| attention | svd | 1 | **0.01065** | 0.56% | 0.77% |
| attention | prune | 2 | 0.02105 | 1.11% | 1.54% |
| attention | svd | 2 | **0.01433** | 1.11% | 1.54% |
| attention | prune | 4 | 0.40925 | 2.23% | 3.08% |
| attention | svd | 4 | **0.02511** | 2.23% | 3.08% |
| mlp | prune | 1 | **0.15713** | 6.27% | 8.65% |
| mlp | svd | 1 | 0.62117 | 6.27% | 8.65% |
| mlp | prune | 2 | **0.34480** | 12.54% | 17.31% |
| mlp | svd | 2 | 0.93102 | 12.56% | 17.34% |
| mlp | prune | 4 | **0.75154** | 25.08% | 34.62% |
| mlp | svd | 4 | 1.85359 | 25.07% | 34.61% |
| all | prune | 2 | **0.35634** | 13.65% | 18.85% |
| all | svd | 2 | 0.91913 | 13.68% | 18.88% |

Executed block-output error, mean over the 24 blocks of each type, `diag` 8,192 tokens (from
`database info`):

| block type | operator | rung 1 | rung 2 | rung 4 |
| --- | --- | --- | --- | --- |
| attention | prune | **0.0698** | **0.1098** | 0.1820 |
| attention | svd | 0.1004 | 0.1150 | **0.1501** |
| mlp | prune | **0.1502** | **0.2207** | **0.3314** |
| mlp | svd | 0.2334 | 0.2964 | 0.4174 |

### K.3 What this changes in the audit's verdicts

1. **C1 is closed in the artefacts, not just the code.** The audit's counterfactual (S5: all 24 MLP blocks at
   rung 1, correct covariance, predicted KL **0.622**) is reproduced at **0.62117**. The all-SVD arm moves from
   KL 2.54 to **0.919** at rung 2; the 327 / 298,139 perplexity figures are dead and must never be quoted.
2. **H1 is confirmed and quantified.** At attention rung 1 the analytic proxy ranks SVD 5.5× better than prune
   (0.0061 vs 0.0334) while the executed block-output error ranks **prune 30% better** (0.070 vs 0.100). The
   "proxy prefers SVD" observation in HANDOFF is a property of the proxy, not of the operators, and the prior
   now reads the executed number.
3. **The effect-size profile in §F.3 survives.** Attention prune-vs-SVD prize: 0.0002 at rung 1, 0.0067 at rung 2,
   0.384 at rung 4 (audit: 0.0072 and 0.388 — attention was never affected by C1). The 10% budget remains a
   null-result regime by construction; the signal lives at 30–40%.
4. **The one-sidedness has flipped, and that is the thesis-relevant fact.** Pruning now wins *every* MLP rung and
   every attention rung ≥ 2 on KL, and wins every rung on the executed block error. "Pruning dominates" is a
   live, honest outcome (AGENTS.md accepts it) — but it is now measured with a working SVD arm.
5. **H2 is untouched.** SVD here is still SVD-LLM (W) without the singular-value repair; the 0.62 vs 0.16 MLP gap
   at rung 1 is exactly the kind of gap SVD-Surgeon claims to close. Task 2.5 remains the decision point.

### K.4 Still open in Stage I

- **1.5** (withdraw the 20-generation probe and every prune-vs-SVD sentence) and **1.7** (one budget string in
  Ch. 1/3 and CONTRACT): both are prose. Ch. 2–3 and `HANDOFF.md` still contain the withdrawn claims
  (`the local proxy ranking is a poor global prior`, "prune dominates", PPL 327). They must be corrected in the
  writing pass **before** the proposal defence; nothing in them is safe to quote today.
- **Adviser sign-off** is needed for two items in this pass: `search.init`/`init_restarts` (M08) and, if the
  stock-forward question stays open, the attention forward path (unchanged by this pass).
- The executed error is measured with one block compressed at a time (dense prefix). It is a *local* diagnostic;
  it says nothing about interaction between blocks, and it is not a substitute for the model-level KL used as
  fitness.
- **Known flake, now diagnosed (not a code defect):** `tests/test_attention_d1.py::test_uneven_pruned_equivalence`
  failed for 3 of 5 parametrisations on one full slow run and passed 80/80 twice after. Cause: the input ids
  were drawn unseeded *and* the `atol=1e-5` bound on final logits sits below the bf16 noise floor of a 23-layer
  cascade (a 1-ulp layer-0 block change becomes 0.24–1.09 in the logits). The head-removal identity itself is
  exact — bitwise in float64. Fixed in a separate test-only change: seeded inputs, and the assertion moved to
  the layer-0 block output (≤ 1e-3, measured floor 6.1e-5, smallest structural signal 4.9e-2). Full evidence,
  including negative controls, in `docs/audit/codebase/d1_tolerance_investigation_2026-12-12.md`.

---

## Appendix — executed probes (reproducible)

All runs used `.venv/Scripts/python.exe` (torch 2.15.0+cu132, transformers 5.23.0), the real
`Qwen/Qwen2.5-0.5B` checkpoint and `outputs/databases/qwen05_probe_v2` (`build_hash 9a4d0c9e…`). The scripts
are archived in `docs/audit/probes/` (`probe_0_obs_identities.py`, `probe_2_operator_ladder.py`,
`probe_3_mlp_localisation.py`, `probe_4_covariance_spaces.py`, `probe_5_counterfactual_fix.py`,
`probe_6_noise.py`, `probe_7_obs_ablation.py`); each is self-contained and re-runnable in seconds
(probe 0) to ~3 min (the model probes) on the RTX 4060.

**S0. OBS identities** (`probe_0_obs_identities.py`, no model, synthetic covariance):
```
[heavy-tailed cond~1e5] cond(H)=9.91e+09
   check1 group_size=1 vs Eq.5   max|dW| = 6.939e-18
   check3 code vs re-invert      max|dW| = 1.388e-17   order identical=True
   check3 downdate vs re-invert  max|dW| = 6.939e-18
[controlled cond 1e1] cond(H)=1.00e+01
   check1 group_size=1 vs Eq.5   max|dW| = 2.776e-17
   check3 code vs re-invert      max|dW| = 4.510e-17   order identical=True
   check3 downdate vs re-invert  max|dW| = 5.551e-17
RESULT: PASS
```

**S1. MAC arithmetic** (`execute_code`) — reproduced every constant in `contract.py` and every target conversion.

**S2. Operator ladder sweep — *superseded 2026-12-12*.** These numbers were measured on the database with the
`gate`/`up` covariance bug (`build_hash 9a4d0c9e…`); every MLP-SVD row and the all-SVD row are artefacts of C1
and must not be quoted. Kept as the record of what the bug did. The re-measured table is §K.2.
```
attention svd    rung 1   KL 0.01061      attention prune  rung 1   KL 0.01095
attention svd    rung 2   KL 0.01414      attention prune  rung 2   KL 0.02129
attention svd    rung 4   KL 0.02502      attention prune  rung 4   KL 0.41308
mlp       svd    rung 1   KL 1.66282      mlp       prune  rung 1   KL 0.15766
mlp       svd    rung 2   KL 2.47233      mlp       prune  rung 2   KL 0.34471
mlp       svd    rung 4   KL 5.23810      mlp       prune  rung 4   KL 0.75100
ALL svd rung 2            KL 2.54166      ALL prune rung 2         KL 0.35672
```

**S3. Localisation of the MLP anomaly** (layer 0, diag split, real block I/O):
```
o_proj rung2 factors: ‖W−AB‖/‖W‖ = 0.200   H-weighted = 2.59e-4   stored proxy = 1.22e-4   cond(H_o) = 3.1e7
mlp rung1 (rank 682): weight rel err gate 3.64e-1 up 4.01e-1 down 3.55e-1
                      block-output rel err (fp32 factors) 0.3452
                      block-output rel err (executed bf16) 0.3452
                      stored proxy 0.00999                       ← off by 34×
mlp rung2 (rank 607): block-output rel err 0.4302   stored proxy 0.01688
mlp rung4 (rank 458): block-output rel err 0.5881   stored proxy 0.03704
down_proj rung1: H-weighted err against its OWN input space = 0.0179   ← correct
gate_proj rung1: H-weighted err vs attention-input H = 0.0039, vs true MLP-input H = 0.0426
```

**S4. Covariance spaces** (layer 0, 16 windows × 512 tokens):
```
tr H[q_in]    = 11.30      (q_proj input  = input_layernorm output)
tr H[gate_in] = 368.11     (MLP input     = post_attention_layernorm output)  ← 32.6×
tr H[o_in]    = 0.23       (o_proj input  = attention output)
tr H[down_in] = 51.15      (intermediate)
gate rung1 error: 0.39% vs H[q_in]   4.26% vs H[gate_in]
```

**S5. Counterfactual fix** (all 24 MLP blocks, rung 1, rank 682, 8×256 test tokens):
```
stored (wrong H)          KL 1.66303
correct MLP-input H       KL 0.62159
```

**S6. Fitness/task noise** (existing 10% hybrid allocation):
```
fitness L=256: 64 windows, mean KL 0.1336, sd 0.0242, SE(8,192 tok) = 0.0043
test    L=512: 40 windows, mean KL 0.1299, sd 0.0181, SE(20,480 tok) = 0.0029
```

**S7. OBS ablation** (all 24 MLP blocks, rung 1 = 480 channels, 9.87% block reduction):
```
OBS-selected + compensation       KL 0.15766
OBS-selected, no compensation     KL 0.32707
random channels, no compensation  KL 0.64121
```

**S8. Test suite** — `.venv/Scripts/python.exe -m pytest tests -q` → `35 passed, 13 skipped in 16.71s`
(the 13 skips are the real-checkpoint/database tests gated on `EVOHYBRID_SLOW=1`).

**Limitations of this audit.** I did not run the 200-generation grid, did not execute the 13 slow tests, did not
read the full appendices of every PDF in the folder, and did not verify publication venues for sources whose PDFs
do not state them. Where I relied on an abstract rather than a full text (LS-PRISM) I say so. The 20-generation
probe numbers quoted from `HANDOFF.md` were not re-run; they are consistent with the JSONs on disk.
