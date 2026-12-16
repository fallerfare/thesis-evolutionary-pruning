# Every arbitrary-looking decision value in Chapter 3 — provenance, register ID, probe audit

**Date:** 2026-12-16
**Object audited:** `docs/thesis/CSC198_Chapter3_external.pdf` (md5 `272e3116…`, 31 form feeds ≈ 32 pages).
Both Word sources carry the same sentences on every value audited here — `CSC198_Chapter3_external.docx`
(`d7d764f0…`) and `CSC198_Chapter3.docx` (`2732908a…`); the sentences quoted below are verbatim from the PDF
text layer, so none of the findings is an export artefact.
**Register audited against:** `docs/vault/decisions/0_DECISION_MATRIX.md` rev. 3 (amended 2026-12-14) and the
sixteen files in `docs/vault/decisions/decision_matrix/`; `AGENTS.md`; `docs/vault/CONTRACT.md`.
**Database quoted:** `outputs/databases/qwen05_probe_v4`, `build_hash 1c7c0d02…` (2026-12-14) unless a probe's
own header says otherwise — several probes predate it and are marked *stale build* below.
**Reproduction:** `./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_value_audit.py` (reads stored
artefacts only; no model, no rebuild). Its output is pasted in §8.

This is a **value-provenance audit**, not a compliance audit. It does not re-adjudicate the chapter-vs-register
status of every row (that is `chapter3_final_verification_2026-12-14.md`); it answers one question per number:
*who chose it, on what basis, and does the archived evidence still produce it?* It supersedes no prior audit;
it carries forward one unresolved finding from `docs/audit/experiments/probe_experiments_methodology_map_2026-12-15.md`
(§4, SVD rank collapse) and adds six findings that audit did not raise (F5–F10).

**Not checked:** Chapters 1, 2 and 4; citation support outside the register's source rows (four quotes were
re-extracted from the local PDFs and are marked **[paper]** below); the full grid; rendering.

---

## 1. Verdict

The chapter's numeric surface is in much better shape than "arbitrary values" implies. Of **80** values
audited, **63** are literature-anchored (verified in the local PDF at the cited location), exactly
re-derived from the geometry, backed by an archived probe whose number I reproduced this session, or declared
design choices consistent with the register; **9** are
thin (evidence exists, the sentence overstates or under-documents it), **5** have no probe behind them (all
declared as untuned settings), and **3** are contradicted by the repository. The problems cluster in six
areas, none of them in the accounting:

| #       | Severity        | Finding                                                                                                                                                                                                                                                                                                                                                                                                                             | Locator                                                                     |
| ------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| **F1**  | **HIGH**        | §3.6.1 demotes the SVD-only arm with a mechanism the built database refutes: *"the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse"*. The v4 manifest holds SVD entries at **all 7 MLP rungs in all 24 MLP blocks**, minimum rank **234 of 896 (26.1 %)**.                                                                                                                                            | §3.6.1 ¶1; `manifest.json` `blocks[]`                                       |
| **F2**  | **HIGH**        | §3.6.2 quotes a **0.009-nat** resolution from the i.i.d. paired SE (1.96 × 0.0048). §3.6.5 adopts the circular block bootstrap as *the only* interval; at b = 10 its SE is 1.61× the i.i.d. one, so the operative threshold is **≈0.015 nats**, not 0.009. The design argument built on 0.009 ("10 % sits at the resolution") survives only in the harder direction.                                                                | §3.6.2 "Power profile"; §3.6.5                                              |
| **F3**  | **MEDIUM–HIGH** | The power warning in §3.6.5 quotes the **single-comparator** conjunction at a 2-SE effect (**14 %**). The confirmatory claim is an **intersection against two comparators**, whose power is the product: **≈1.9 %** (the product assumes independence; the two comparisons share the hybrid allocation and the windows, so 1.9 % is the conservative bound). The rule is stated correctly; its cost is understated by ~7×.          | §3.6.5 "Decision rule"; probe `statistics_365` §F                           |
| **F4**  | **MEDIUM**      | §3.4.6's illustration — *"the executed number ranks pruning ahead of SVD on attention blocks while model-level KL ranks SVD ahead"* — holds only at attention **rungs 1–2**; from rung 3 the executed error ranks **SVD** lower in 19–24 of 24 blocks, i.e. it agrees with model KL. The conclusion (local error is not a comparator) stands; its stated example does not.                                                          | §3.4.6; `block_errors.json`                                                 |
| **F5**  | **MEDIUM**      | Three values are quoted as settled although their register rows are **Proposed/Open**: the 3-seed design (E09, *Proposed*), `patience = 40` (E08, *Open*), and the **8 GB** envelope in Table 3.9 — the only post-decision 200-generation record reports **9.30 GB allocated / 10.04 GB reserved** VRAM on an 8,188 MiB card, i.e. the run spilled to shared memory under WDDM, which also makes its 3.12 h timing spill-inclusive. | Table 3.6 row "Seeds"; §3.5.4; Table 3.9; `f61_staged_retimed_t020_s0.json` |
| **F6**  | **MEDIUM**      | The materiality floor cannot bind: 0.0011–0.0020 nats is **7.5–13.6× below** the block-bootstrap threshold (0.015). Condition (ii) of the three-part decision rule is therefore implied by condition (i) and does no inferential work.                                                                                                                                                                                              | §3.6.5 "Decision rule"; §3.6.2                                              |
| **F7**  | **LOW–MEDIUM**  | §3.3.3 says the matched-token 512-vs-2,048 arm *"showed no stability gain from the longer window"*. Probe 26 shows the 2,048 residual **lower in all nine measured spaces** (2.8–15.5 % apart) with **mixed** doubling drift (512: 1.20–7.52 %; 2,048: 0.29–9.45 %) and different sampled windows. "No clear gain, confounded by text" is defensible; "no gain" is stronger than the probe.                                         | §3.3.3 ¶3; probe 26                                                         |
| **F8**  | **LOW**         | Sign inconsistency inside one sentence: the prefix bias is quoted as *"−3.5 to −4.0"* for perplexity and *"0 to +0.014"* for KL. Measured under the same convention, the KL term is **0 to −0.0145** (the prefix **understates** KL); as written the KL direction is inverted.                                                                                                                                                      | §3.3.2 ¶2; probe 25                                                         |
| **F9**  | **LOW**         | The budget-range sentence cites DarwinLM as having "evaluated" 10–30 %; its searched models are at **50–60 %** sparsity and its 0–50 % sweep is a one-shot-comparator figure. The claim is defensible at strength B, but as written it implies comparability the source does not give.                                                                                                                                              | §3.2.3 ¶1; DarwinLM §4 / Fig. 3 **[paper]**                                 |
| **F10** | **LOW**         | Register, not chapter: `13_ENGINEERING_AND_REPRO` S07 says "float32 factors" while the chapter, config and `database.py` all store **bf16** (`build.storage.dtype`). The chapter is right; the register row is stale.                                                                                                                                                                                                               | S07 vs §3.4.4                                                               |

**What is *not* a problem, and why** (the "do not fix these" list): the 30 % budget stop, the 0.5 pp band,
the 0.05 pp margin, the 512/2,048/16/3 % values the user asked about individually — see §3 and §6. Each is
either literature-anchored or probe-anchored, and the probes reproduce to the digit. The chapter's failure
there is **not stating the evidence it already has**, not lacking it.

---

## 2. How to read the tables

Class is the register's own vocabulary (LIT-A explicit in a source; LIT-B composed from published elements;
OWN a design choice; OWN-E a design choice justified by a measurement made in this repository; ENG an
engineering constraint). *Probe* names the archived artefact; **[reproduced]** means I re-read that file this
session and the quoted number is in it; **[register]** means the number comes from the register row and I did
not re-run its probe; **[stale build]** means the probe predates `1c7c0d02…` and may not be quoted as a
current absolute value (its structure usually survives).

Verdict vocabulary: **DEFENSIBLE** (evidence exists and is quoted correctly), **THIN** (evidence exists but
the sentence overstates or under-documents it), **NO PROBE** (own/inherited choice; fine if labelled, fatal if
presented as measured), **CONTRADICTED**, **REGISTER-LAGS** (chapter right, register stale).

---

## 3. The four values the user asked about directly

Verbatim excerpts from the PDF, then the audit:

| Excerpt (verbatim) | Value(s) |
|---|---|
| "Budgets are stated as reductions of whole-model counted MACs: 10%, 20%, and 30%. … Budgets stop at 30% because on the 0.5B model a deeper target would consume most of the MLP ladder's depth and pin the attention blocks near their floor…" | 10/20/30 %; stop at 30 % |
| "…with the band width δ set to 0.5 percentage points of the dense whole-model count. The upper bound enforces the budget… The band is a design choice of this study and a feasibility envelope only…" | δ = 0.5 pp |
| "…cut into non-overlapping 512-token windows; the window order is permuted once with a recorded seed…" | 512-token training windows |
| "…it is computed using the first 16 windows of the covariance split. Consequently, this diagnostic is in-sample with respect to the activation covariance…" | 16 windows / 8,192 tokens |
| "…segmented into non-overlapping 2,048-token windows with no context carried across windows. … the 2,048-token context follows the evaluation settings of Frantar et al. (2022)…" | 2,048-token test context; 146 windows |
| "…must change by less than 3% when the calibration sample is doubled from 128 to 256 windows. … the 3% bound is the same sensitivity figure SVD-LLM reports for calibration-data changes (Wang et al., 2024), applied here to the reconstruction residual rather than to final quality…" | 3 % drift; 128→256 |

| Value | Register row | What the basis actually is | Is it ours? | Verdict |
|---|---|---|---|---|
| **30 % stop** | M07 (adviser-accepted 2026-12-13), C69 | Two independent reasons, both stated or derivable: (a) **coverage**, not a limit — ASVD demonstrates 10–30 % model-size compression ("ASVD can compress a network by 10%-30%", abstract **[paper]**) and SVD-LLM reports 20–80 % (Table 1 **[paper]**), so 10/20/30 samples the shallow end of the published range; (b) **space**, not quality — at 0.5B a 30 % whole-model target needs a **41.41 % block cut**; the next step (40 %) needs **55.22 % block** and consumes ~86 % of the 7-rung MLP ladder with attention at its floor, i.e. it leaves no allocation freedom for the thing the thesis measures. 30 % itself is not at the edge: the built ladder reaches **50.57 % whole-model**. | Own, with a literature bracket. The *stop* is ours (C69); the *range* is published. | DEFENSIBLE. One wording fix: "20 % and above in Wang" should read **20–80 %**, and the sentence should say the ASVD range is *model-size*, not counted-MAC. |
| **0.5 pp band (δ)** | M11, M09 | The band is a **feasibility** envelope, not a matching claim, and its price was measured: on the fitness split a 0.50 pp slip costs **0.0110 / 0.0204 / 0.0158 KL** at 10/20/30 % (v4 slope probe **[reproduced]**), i.e. 1.2–3× the operator effect the study expects. The band is also 21.5 head steps / 1.91 MLP rungs at 0.5B **[reproduced]**, wide enough that no shared-fraction allocation lands inside it — which is why the repair exists (B03/E15). Its *size* is bracketed by published practice: EvoPress flags sparsity values "more than 0.5 % below the target" (Table 18) **[paper, per source register #40]**. | Own (δ = 0.005), literature-bracketed. | DEFENSIBLE but **under-argued in §3.2.3**: the chapter calls it "a design choice" and never quotes the 0.011–0.020 KL it can manufacture. One sentence fixes this, and it is the same sentence §3.6.3 needs. |
| **0.5 pp vs 0.05 pp (two numbers)** | M09, B08 | Different objects: 0.5 pp **admits** an allocation as feasible; 0.05 pp **compares** two arms at a common anchor. 0.05 pp = 246,981 MACs = **2.154 head steps = 8.61 quanta** of the 28,672-MAC lattice **[reproduced]** — representable, and reachable in ≤12 moves on the stored plans (probe `band_width_operational` **[reproduced]**). Its price is 0.0011–0.0020 KL. | Own-E. | DEFENSIBLE. The chapter states the distinction correctly in the Table 3.9 row; §3.6.3 should carry the "2.15 steps / 8.6 quanta" arithmetic it currently keeps only in the register. |
| **512-token windows** | D13 | **Deliberate deviation from the field.** GPTQ/SparseGPT calibrate at the model's maximum context ("the full context size of our models") **[paper, register #33]**; 512 is chosen for cost and tested against a matched-token 2,048 arm (probe 26) that showed residuals 2.8–15.5 % apart, lower at 2,048, and mixed drift — so the choice is *not* free, and the chapter under-reports that. | Own, labelled a cost-driven departure. | THIN (F7): keep 512, but replace "no stability gain" with "no clear gain at matched tokens, and the arms sample different windows". |

---

## 4. Master inventory — every value, its ID, its basis, its probe

### 4.1 Model and counted-MAC accounting (§3.2)

| # | §/Table | Value as written | Register | Class | Basis (who chose it, on what) | Probe / evidence | Verdict |
|---|---|---|---|---|---|---|---|
| V01 | §3.2.1 | Qwen2.5-0.5B primary; 1.5B scale check, one budget one seed | S01, S02 | OWN+ENG | 0.5B fits the 8 GB card for build *and* search; 1.5B same block family, different geometry, out of the matrix by adviser decision | `profile_10gen.json` 5.73 GB **[reproduced]** | DEFENSIBLE |
| V02 | §3.2.1 | bf16 load, pinned revision | S07, S01 | OWN-E | bf16 halves footprint; revision `060db649…` pinned in every record | probe headers **[reproduced]** | DEFENSIBLE |
| V03 | §3.2.1 | 48 searchable blocks = 24 attention + 24 MLP | S09 | LIT-B | DarwinLM's per-module granularity plus our operator gene; derived, not chosen | manifest: 48 blocks **[reproduced]** | DEFENSIBLE |
| V04 | §3.2.2 | q,k,v,o,gate,up,down + `lm_head`; embed/`QKᵀ`/AV/norm/softmax/RoPE/residual excluded | M01–M06 | OWN (Locked) | No paper counts this way; defended as *stated, exact, length-invariant, identical for every arm* | contract arithmetic **[reproduced]** to the digit | DEFENSIBLE — the strongest block in the chapter |
| V05 | §3.2.2 | `lm_head` 27.56 % / 15.12 % of whole model | M02 | OWN (Locked) | Excluding it would let a 30 % target be met by cutting 30 % of the blocks | 136,134,656/493,961,216 **[reproduced]** | DEFENSIBLE |
| V06 | §3.2.2 | "credits 30.4 % of a pruned head's saving at 2,048 tokens" | M04/V17 | OWN | Derived: 114,688 / (114,688 + 2·2,048·64) | **[reproduced]** 30.43 % | DEFENSIBLE (this is a *limitation* stated in the chapter's favour) |
| V07 | §3.2.3 | 10 / 20 / 30 % whole-model targets | M07 | OWN + LIT bracket | Coverage, not a limit: ASVD 10–30 % model size; SVD-LLM 20–80 % | §3 above; C69 | DEFENSIBLE (wording fixes in F9) |
| V08 | §3.2.3 | stop at 30 % | C69/M07 | OWN-E | 41.41 % block at 30 %; 40 % needs 55.22 % block, ~86 % of MLP depth, attention at floor | contract conversion **[reproduced]**; C69 arithmetic **[register]** | DEFENSIBLE |
| V09 | Table 3.3 | block conversions 13.80 / 27.61 / 41.41 % (0.5B); 11.78 / 23.56 / 35.34 % (1.5B) | M08, M10 | OWN-E | Equation 3.2, recomputed | **[reproduced]** exact | DEFENSIBLE |
| V10 | §3.2.3 | band δ = 0.5 pp of dense whole model | M11 | OWN-E | Feasibility envelope; price 0.011–0.020 KL; published practice flags 0.5 % off-target | slope probe **[reproduced]**; band probe 21.5 steps **[reproduced]** | THIN (price not stated in the chapter) |
| V11 | Eq. 3.3 | feasibility on actual stored MACs, never nominal | M11, M12 | OWN-E | The nominal-level failure mode is documented | `test_payload_macs_match_stored` | DEFENSIBLE |

### 4.2 Data preparation and splits (§3.3)

| #   | §/Table       | Value as written                                                                                                               | Register      | Class                 | Basis                                                                                                                                                                      | Probe / evidence                                                                                | Verdict                                                                                                                                        |
| --- | ------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| V12 | §3.3.1        | WikiText-2 raw, Qwen tokenizer, no filtering, one recorded permutation (`split_seed 0`)                                        | D01, D03      | LIT-B                 | OBS-family norm: calibrate on held-out train text                                                                                                                          | probe 19 header `split_seed 0` **[reproduced]**                                                 | DEFENSIBLE                                                                                                                                     |
| V13 | §3.3.1        | non-overlapping **512-token** training windows                                                                                 | D13           | ENG→OWN-E             | Cost-driven deviation from the field's max context; tested at matched tokens                                                                                               | probe 26                                                                                        | THIN (F7)                                                                                                                                      |
| V14 | §3.3.1        | **256** covariance windows = 131,072 tokens                                                                                    | D02           | OWN-E                 | Doubling 128→256 halves the drift on 11/12 spaces and costs +4.5 s                                                                                                         | probe 19 timing 4.81→9.28 s **[reproduced]**                                                    | DEFENSIBLE                                                                                                                                     |
| V15 | Table 3.4     | fitness: 64 windows; screen = first 32 × 256 = 8,192 tok; mid = same 64 × 512 = 32,768; finalist = disjoint 128 × 512 = 65,536 | D05, D14, E14 | OWN-E                 | Sizes set from probe 18's sign accuracy; disjoint finalist block so the last decision is not made on screening data                                                        | probe 18 **[reproduced]**                                                                       | DEFENSIBLE                                                                                                                                     |
| V16 | §3.3.1/§3.4.6 | **first 16** covariance windows (8,192 tok) for the block-error diagnostic                                                     | C77, C80      | OWN-E+ENG             | One block at a time in the real forward pass; 285 s for 960 candidates; explicitly in-sample                                                                               | `block_errors.json` header `cov[:16]`, 8,192 tokens **[reproduced]**                            | DEFENSIBLE (and the in-sample caveat is stated in the right place)                                                                             |
| V17 | §3.3.2        | test = whole stream, **2,048**-token windows, **146** windows, **298,862** positions                                           | D07, V13      | OWN-E                 | Dense PPL 17.20 at 512 vs **13.08** at 2,048; 2,048 is the model maximum the field evaluates at; whole stream follows EvoPress                                             | probes 16/27 **[reproduced]** 13.0763, 146, 298,862                                             | DEFENSIBLE                                                                                                                                     |
| V18 | §3.3.2        | prefix bias "−3.5 to −4.0 PPL" and "0 to +0.014 KL"                                                                            | V13           | OWN-E                 | Measured on four allocations, three protocols                                                                                                                              | probe 25: dPPL +3.45…+4.04, dKL **0…−0.0145** **[reproduced]**                                  | THIN (F8: KL sign inverted)                                                                                                                    |
| V19 | §3.3.3        | **3 %** relative drift when the sample is doubled 128→256                                                                      | D12           | OWN-E + LIT-A         | The 3 % number is SVD-LLM's own calibration-sensitivity bound — *on final performance*, not on the residual; the chapter says so and moves it to the residual deliberately | SVD-LLM §"Impact of Calibration Data": "no more than 3%" **[paper]**; probe 19                  | DEFENSIBLE — the cleanest literature transfer in the chapter                                                                                   |
| V20 | §3.3.3        | probe rung = **960 MLP channels / 3 query heads**                                                                              | D12           | OWN-E                 | The probe's fixed rung (MLP rung 2, attention rung 3 at the 480/896 step ladder)                                                                                           | probe 19 `scope_note` **[reproduced]**                                                          | DEFENSIBLE                                                                                                                                     |
| V21 | §3.3.3        | **11 of 12** spaces, 0.19–2.76 %, exception `L23.o_input` **7.03 %**, gate/up 0.83–2.76 %                                      | D12           | OWN-E                 | Per-space criterion with the exception visible; no universal threshold exists                                                                                              | probe 19 **gate** file **[reproduced]**: 11/12, 0.192–2.758 %, 7.03 %, MLP-input 0.83/1.68/2.76 | DEFENSIBLE — **but quote the `_gate` file**: the older `probe_19_cov_stability_256.json` lacks the three `mlp_input` residuals and yields 8/12 |
| V22 | §3.3.3        | the 1 % Frobenius change is reported as a diagnostic only                                                                      | D11           | UNSUPPORTED→withdrawn | It can never fire: 1.39–7.66 % at 256 windows                                                                                                                              | probe 19 §7(a) **[register]**                                                                   | DEFENSIBLE (correctly demoted)                                                                                                                 |
| V23 | §3.3.3        | calibration context 512, matched-token 2,048 arm reported                                                                      | D13           | ENG→OWN-E             | Cost-driven; counter-evidence (LoRAP, Olica) named                                                                                                                         | probe 26                                                                                        | THIN (F7)                                                                                                                                      |

### 4.3 Operators (§3.4.1–3.4.4)

| # | §/Table | Value as written | Register | Class | Basis | Probe / evidence | Verdict |
|---|---|---|---|---|---|---|---|
| V24 | §3.4.1 | `G = I` for both operators; layer-wise objective | C07, R14 | LIT-A (Locked wording) | DarwinLM Eq. 3 and SVD-LLM Eq. 1 use the same objective; sharing it is what keeps the comparison fair | source register #1–#2 | DEFENSIBLE |
| V25 | §3.4.2 | damping **1 %** of the mean diagonal | C13 | LIT-A | SparseGPT §4: "we choose 1 % … 0.001 to 0.1 appear to perform quite similar" **[paper]** | source register #9 | DEFENSIBLE |
| V26 | §3.4.2/§3.4.4 | float64 Cholesky/SVD; bf16 storage | C13, S07, C58 | OWN-E + LIT-A | float64 forced by a 3.8e-19 difference rotating SVD bases; bf16 for disk | `build.storage.dtype = bfloat16` **[reproduced]** | DEFENSIBLE; register S07 says "float32 factors" — **REGISTER-LAGS** (F10) |
| V27 | §3.4.2 | four input spaces, each matrix whitened with its own | C71, C55 | OWN-E | A width check cannot catch a wrong space (both 896 wide); `tr H` 11.30 vs 368.11 | `test_covariance_space` | DEFENSIBLE |
| V28 | §3.4.3 | MLP group = **32** channels | C41 | LIT-A + OWN-E | DarwinLM constrains the *count* to a multiple of 32 (partition is our adaptation); 32 is a declared space boundary, fixed for every arm | probe 28 (group 8–128 spans 0.2–0.5 of one rung in local error) **[register]** | DEFENSIBLE — as a boundary, not a quality optimum; the chapter's "group size used by Tang" is slightly stronger than the source (it constrains the count) |
| V29 | §3.4.3 | attention group = one whole query head; K/V never pruned | C42, C65 | LIT-A | DarwinLM per-head basis; "we avoid pruning the K and V matrices" under GQA **[paper]** | source register #4–#5 | DEFENSIBLE |
| V30 | §3.4.3 | saliency `tr(W_G (H⁻¹_GG)⁻¹ W_Gᵀ)`, not a sum of channels | C43 | LIT-A | DarwinLM Eq. 4; the sum-of-channels form is the classic mis-implementation | probe 0 | DEFENSIBLE |
| V31 | §3.4.3 | greedy removal, `H⁻¹` downdated exactly | C45 | OWN | The source states a joint choice; the sequence is ours (SparseGPT/OBT-style) and is labelled greedy everywhere | probe 0 (downdate to 1.4e-17) | DEFENSIBLE — the chapter never says "optimal" |
| V32 | §3.4.4 | SVD scope q/o + gate/up/down; k/v dense | C51 | LIT-B | SVD-LLM compresses linear layers generally; the K/V exclusion is DarwinLM's GQA argument applied to another operator — ours | manifest entries **[reproduced]** | DEFENSIBLE (described as a composition) |
| V33 | Eq. 3.7 | `A = U_rΣ_r`, `B = V_rᵀS⁻¹` split | C52 | OWN-E | Storage convention; same product at every rank, different conditioning | `database.whitened_svd_factors` | DEFENSIBLE |
| V34 | §3.4.4 | no LoRA, no sequential update | C54, C53 | OWN | Training-free premise; SVD-Surgeon's repair is identically zero under `G = I` (`δσ_S = 0` at 6.7e-16 with a 4.1e-3 control) | `SVD_SURGEON_G_EQUALS_I_DERIVATION.md` **[register]** | DEFENSIBLE — the strongest "we did not weaken SVD" argument in the project |

### 4.4 Ladder (§3.4.5) and database verification (§3.4.6)

| # | §/Table | Value as written | Register | Class | Basis | Probe / evidence | Verdict |
|---|---|---|---|---|---|---|---|
| V35 | §3.4.5 | Δ = 10 % of `intermediate` rounded to 32 → **480** / **896** | C61 | OWN-E | `round₃₂(0.10·I)`; 9.868 % / 10.000 %; the rule is the justification, the number its realisation | config + validation | DEFENSIBLE |
| V36 | §3.4.5 | **seven** rungs; deepest keeps ≥ **30 %** → 3,360 / 6,272 (1,504 / 2,688 kept) | C62, C64 | OWN + ENG | A ladder used to 91 % of its depth is not an allocation space; 7 steps keep ≥30 % in both geometries; the floor is *derived*, never declared twice | config validation | DEFENSIBLE — cap is a space boundary, not a quality claim |
| V37 | §3.4.5 | **one head** per rung, floor = `kv_heads` → 12 / 10 removable | C65, C66 | LIT-A + OWN-E | A head is the operator's unit; any plausible percentage rounds to one head in both models; the floor is one query head per KV group | config validation | DEFENSIBLE |
| V38 | §3.4.5 | SVD rank solved to match prune's cheap-MACs: **exact** for attention, **≤0.05 %** of a block for MLP | C67 | OWN-E | Pairing is what makes the operator gene meaningful | manifest **[reproduced]**: attention delta 0 at all 12 rungs; MLP max **0.0499 %** | DEFENSIBLE |
| V39 | §3.4.5 | a rung is offered with both operators only if costs differ by **<0.1 %** of the block | C68 | OWN-E+ENG | The gate; set 2× the largest observed MLP residual (0.0499 %) so no rung is lost | manifest `switch_table` **[reproduced]**: `pairing_ok` true, all 19 rungs | THIN — two tolerances (0.05 % stated match, 0.1 % gate) in one paragraph; a panel will ask which is the rule. Say: 0.05 % is the achieved bound, 0.1 % the admission gate |
| V40 | Table 3.5 | envelope **50.57 %** / **59.56 %** | M13 | OWN-E | Computed from the built ladder, whole-model denominator | config `max_whole_reduction` **[register]** | DEFENSIBLE — unit must be quoted every time |
| V41 | §3.4.5 | MLP = **87.7 %** of block MACs; one MLP rung **0.2612** pp; one head **0.0232** pp | M10, B08 | OWN-E | Geometry, deriving the split's reachable range | **[reproduced]** 87.69 %, 0.2612, 0.0232 | DEFENSIBLE |
| V42 | §3.4.5 | attention share reachable **4.25–17.17 %** (dense 12.31 %) at 20 %, from a **24-generation** cross-type probe | E11, R10 | OWN | Mechanism check with the database surrogate, not KL | probe 20 **[reproduced]** — **stale build (`5f62dc21…`)**; G7 is the KL-backed repeat | THIN: the range is a searchability result on an old hash; the chapter's "so the split is searched but within that range" is right, the number needs a re-run |
| V43 | §3.4.6 | executed error on `cov[:16]`, in-sample, read by nothing | C72, C77, C80 | OWN-E | It localised C1 and is not comparable across operators at every rung | `block_errors.json` header **[reproduced]** | DEFENSIBLE |
| V44 | §3.4.6 | "executed error ranks prune ahead on attention, model KL ranks SVD ahead" | C59 | OWN-E | — | rung-dependent: prune wins only rungs 1–2; SVD 19–24/24 from rung 3 **[reproduced]** | **CONTRADICTED (F4)** |
| V45 | §3.4.6 | checks: dense round trip; stored = recomputed MACs; OBS = LS refit; SVD error = discarded singular values; head removal = zeroed `o`; own-space whitening; cache equivalence | M12, C56, C49 | OWN-E | These are the tests that caught C1 and the space bug | `tests/` | DEFENSIBLE |

### 4.5 Search (§3.5)

| # | §/Table | Value as written | Register | Class | Basis | Probe / evidence | Verdict |
|---|---|---|---|---|---|---|---|
| V46 | §3.5 | elitist (1+λ) with level-switch mutation | E01 | LIT-A | EvoPress Alg. 1; **the convergence theorem is explicitly not invoked** (linear fitness, uniform steps) | source register #20–#21 | DEFENSIBLE |
| V47 | §3.5.1 | 48 genes, one `(operator, rung)` per block | E02 | LIT-B | DarwinLM chromosome + our operator bit | — | DEFENSIBLE |
| V48 | Table 3.6 | **λ = 16** | E07 | LIT-A (inherited) | EvoPress 16/64 and **DarwinLM λ = 16**; declared untuned, no sweep | DarwinLM §4 "we set the number of generations to 200. For each generation, we generate λ = 16 offspring" **[paper]** | DEFENSIBLE — and better supported than the table's own basis cell says |
| V49 | Table 3.6 | **200** generations | E06 | OWN-E (decided 2026-12-14) | Five 200-gen runs still improving at the cap (0.085–1.51 % over the last 50 vs 11–43 % over 25–50); it **binds**, no convergence claim | `f61_staged_retimed_t020_s0.json` (3.12 h) **[reproduced]** | DEFENSIBLE |
| V50 | §3.5.4 | **40** consecutive generations without improvement | E08 | OWN | A cost guard only; nothing establishes 40 = convergence; it never fired | — | **NO PROBE / register still Open (F5)** — the chapter's wording is honest but the row is not closed |
| V51 | §3.5.4 | best of **3** random feasible allocations | E10 | OWN-E | Proxy and fixed-rule starts dominated the result (2.865 vs 0.567 KL); random starts are also EvoPress's | `init_random_smoke.json`; adviser-accepted 2026-12-13 | DEFENSIBLE (measured, though on the pre-rebuild database) |
| V52 | §3.5.4 | **Poisson(2)** level switches, clipped 1–3 | E12 | OWN | Declared, not tuned; EvoPress applies one per child | — | **NO PROBE** — acceptable only because the chapter says "declared settings, not tuned"; report realised counts per run |
| V53 | §3.5.4 | cross-type move **p = 0.3** | E12 | OWN | Added so the attention/MLP split is a searched quantity; 175/400 single draws accepted from a random ×3 start (probe 20) | probe 20 **[reproduced, stale build]** | NO PROBE for the value 0.3; the *mechanism* is probed |
| V54 | §3.5.4 | operator switch **p = 0.3** | E12 | OWN | Same | — | **NO PROBE** (declared) |
| V55 | §3.5.3/Table 3.6 | stages **16 @ 8,192 → 4 @ 32,768 → 1 @ 65,536** | E14, D05 | LIT-A (schedule) + OWN-E (sizes) | EvoPress Table 8 and DarwinLM's [1024, 2048, 4096, 8192]; sizes from probe 18 | probe 18 **[reproduced]**; 3.2× cheaper than flat 64 K | DEFENSIBLE |
| V56 | §3.5.3 | one-rung move ≈ **0.0014** nats; sign accuracy **80 / 93 / 100 %** at 8K/32K/64K | E14, D05 | OWN-E | Probe 18 at 16/64/128 windows of 512 tokens | **[reproduced]** 0.001448; 0.797 / 0.931 / 1.000 | DEFENSIBLE (qualifier: production screening is 32×256, same tokens, different segmentation — the chapter says so) |
| V57 | §3.5.4 | accept only if strictly lower by **>10⁻¹²** | E16 | OWN | Tie drift on plateaus; applied 2026-12-14 | `tests/test_housekeeping.py` | DEFENSIBLE |
| V58 | Table 3.6 | **3** seeds (0, 1, 2) | E09 | OWN-E | Reported spread; the register row is still **Proposed** (adviser sign-off owed) | — | **THIN (F5)**: the chapter states the design as settled |
| V59 | §3.5.4 | band repair: fewest single-rung moves, operator preserved; discard and redraw if unrepairable | E15, E05 | OWN-E | A shared fraction has no in-band point (one rung on all MLP blocks = 6.27 pp), so repair is forced | 10k-mutation fuzz test; band probe **[reproduced]** | DEFENSIBLE |
| V60 | §3.5.4 | finalist decision made on data the screening stage never saw | E14 | OWN-E | Disjoint block B, asserted in `stages.py` | register 2026-12-14 note | DEFENSIBLE |

### 4.6 Comparison, statistics and limits (§3.6–3.7)

| # | §/Table | Value as written | Register | Class | Basis | Probe / evidence | Verdict |
|---|---|---|---|---|---|---|---|
| V61 | §3.6.1 | six conditions, all restrictions of one database | B01 | LIT-B | EvoPress/DarwinLM comparator sets, composed | — | DEFENSIBLE |
| V62 | §3.6.1 | "SVD-only is supporting … MLP ladder cannot be traversed by SVD … rank collapse" | B01/B05 | — | — | manifest: SVD at all 7 MLP rungs, 24/24 blocks, min rank 234 **[reproduced]** | **CONTRADICTED (F1)** |
| V63 | Table 3.7 | fixed rule = attention SVD / MLP prune | B04 | LIT-A | SPQ and LoRAP hand assignment **[paper, register #26–27]** | — | DEFENSIBLE |
| V64 | §3.6.1 | uniform arm = shared level + budget repair; named "not strictly uniform" | B03 | OWN-E | A shared fraction has **no** in-band point at any target; repair is forced and reported | band probe **[reproduced]** | DEFENSIBLE |
| V65 | §3.6.1 | random search escalates one draw, screening fidelity only | B06 | LIT-A | EvoPress initialises by uniform sampling; a single draw is not a baseline | — | DEFENSIBLE |
| V66 | §3.6.2 | **36** searching runs + **9** constructed = **45**; +4 at 1.5B = **49** | B10 | OWN-E | 4 searching × 3 targets × 3 seeds + 3 static × 3 × 1 | `experiments.py:25,76,133` **[code]** | DEFENSIBLE |
| V67 | §3.6.2 | **3.12 h** per 200-gen staged run; **~112 h** for 36; **~140 h** total | B10/I | OWN-E | Measured on the current build, then multiplied; the record carries no device field, and its 9.30 GB peak implies spill, so 3.12 h is an upper bound on a clean card | `f61_staged_retimed_t020_s0.json`: 11,249 s **[reproduced]** | DEFENSIBLE (with the spill caveat of F5) |
| V68 | §3.6.2 | paired SE **0.0048**; resolution **0.009** nats | V14, V15 | OWN-E | 1.96 × i.i.d. paired SE on 146 windows | `statistics_365`: 0.004736 **[reproduced]** → 0.0093 | **CONTRADICTED as the operative number (F2)**: block-10 threshold 0.0149 |
| V69 | §3.6.2 | materiality floors **0.0011 / 0.0020 / 0.0016** nats | V15 | OWN-E | local KL-per-pp slope × the 0.05 pp margin | slope probes v4 **[reproduced]** 0.00110 / 0.00204 / 0.00158 | DEFENSIBLE as a number; **F6** on its role in the rule |
| V70 | §3.6.3 | margin **0.05 pp** of the whole model, anchor at the target | M09, B08 | OWN-E | 2.15 head steps / 8.6 quanta, representable and reachable; price 0.0011–0.0020 | **[reproduced]** | DEFENSIBLE |
| V71 | §3.6.3 | ≤ **K = 24** deterministic fitness-blind moves; unmatched pairs reported | B08 | OWN-E | One move cannot close 0.46/0.25 pp residuals (8–9 moves); 24 bounds it; never consulted on KL | `matching.py`; replanned stored pair matches at 8/9 moves **[register]** | DEFENSIBLE |
| V72 | §3.6.3 | "lands inside it by chance about one time in ten" | B08 | OWN | 0.05/0.50 of the band | **[reproduced]** 0.10 | DEFENSIBLE |
| V73 | §3.6.5 | 146 windows, **2,047** scored per window, **298,862** positions | V12, V13 | OWN-E | T−1 predictions per window, same count for KL and PPL | probe 16/statistics **[reproduced]** | DEFENSIBLE |
| V74 | §3.6.5 | lag-1 ≈ **0.5**; dependence within 3 windows; block **b = 10**; **10,000** resamples; SE inflation **1.6**; b = 20 leaves 7 blocks | V14 | OWN-E | Measured on stored per-window vectors | `statistics_365` §C **[reproduced]**: acf1 0.465–0.499, SE ratio 1.61 | DEFENSIBLE |
| V75 | §3.6.5 | 2-SE effect detected in all three seeds **~14 %** of the time | R05, V14 | OWN-E | Probe's independent-conjunction figure | `statistics_365` §F: 0.137 **[reproduced]** | **THIN (F3)**: the claim needs the two-comparator intersection ≈1.9 % |
| V76 | §3.6.5 | Holm across the three budgets for a cross-budget sentence; none within a budget | R05 | OWN | Intersection within a budget, family-wise across; declared | — | **NO PROBE** — a policy, correctly declared |
| V77 | Table 3.8 | dense sanity anchor **13.08** PPL at 2,048 | D07 | OWN-E | Reproduce the known dense number before reading any result | probes 16/25/27: 13.0763 **[reproduced]** | DEFENSIBLE |
| V78 | §3.6.4 | zero-shot subset ARC-E/C, PIQA, HellaSwag, WinoGrande; deferred | V05, V06 | LIT-B | De-facto standard subset; execution deferred so it cannot delay the matrix | adviser-approved 2026-12-13 | DEFENSIBLE |
| V79 | Table 3.9 | **8 GB** GPU memory; chunked logits, cached/streamed teacher | I01, I02 | ENG | Hardware envelope; the schedule exists because of it | `profile_10gen` 5.73 GB compliant; **retimed run 9.30 GB alloc / 10.04 reserved** **[reproduced]** | **THIN (F5)**: the claim is not established for the current staged schedule |
| V80 | Table 3.9 | bf16 evaluation; 3 seeds; search to a cost cap; random control screens only | S07, E09, E06, B06 | various | All declared as limits | — | DEFENSIBLE (E09 caveat: F5) |

**Count:** 80 rows. DEFENSIBLE 63 (one of them, V26, also carries a register-lag note); THIN 9 (V10, V13, V18, V23, V39, V42, V58, V75, V79); NO PROBE 5 (V50, V52, V53, V54, V76); CONTRADICTED 3 (V44, V62, V68).

---

## 5. Probe audit — does each probe actually carry the value it is cited for?

| Probe | Build | What it measures | Value it carries | Status |
|---|---|---|---|---|
| `probe_19_cov_stability_256.py` (output `…_gate.json`) | `5f62dc21…` | SVD residual at 8→256 covariance windows, 12 spaces, fixed probe rung | the 3 % criterion, 256 windows, 11/12, 0.19–2.76 %, 7.03 % | **sound**; quote the `_gate` output file, not the earlier one (which stores 8/12) |
| `probe_18_near_tied.py` | `5f62dc21…` | sign accuracy of a one-rung move vs tokens | 0.0014 nats, 80/93/100 %, staged sizes | **sound**; segmentation differs from production (32×256 vs 16×512) — the chapter already qualifies it |
| `probe_16_test_coverage.py` | `5f62dc21…` | dense PPL/KL at 256/512/1024/2048 and prefix/spread sampling | 2,048 context, 13.08, stream vs prefix | **sound** |
| `probe_25_test_protocol.py` | `5f62dc21…` | four configurations × three protocols | prefix bias, KL sign | **sound on magnitude; the chapter inverts the KL sign (F8)** |
| `probe_27_production_2048_protocol.py` | `dd101fe7…` | production `evaluate_test` on the 146×2,048 split | dense 13.08, staged 0.3715/18.481 | **sound** |
| `probe_26_calibration_window_length.py` | `dd101fe7…` | 512×128 vs 2,048×32 at matched 65,536 tokens | calibration context choice | **sound; the chapter's "no gain" overstates it (F7)** |
| `probe_band_width_operational.py` | `dd101fe7…` | repair cost of δ = 0.5/0.25/0.1/0.05 pp | 0.05 pp representability and reachability | **sound** |
| `probe_mac_tolerance_slope_t{0.10,0.20,0.30}.py` | `1c7c0d02…` | local KL vs realised MAC at each target | 0.5 pp and 0.05 pp KL price; materiality floors | **sound and current** — the only tolerance evidence on the rebuilt database |
| `probe_statistics_365.py` | `5f62dc21…` (input data) | per-window vectors, dependence, block bootstrap, power | SE 0.0048, b = 10, 1.61, 14 % | **structure sound, absolute KLs stale**; it is what makes F2 and F3 visible |
| `probe_20_cross_type_split.py` | `5f62dc21…` | reachable attention/MLP split; mutation moves it | 4.25–17.17 %, 12.31 % | **stale build**; the mechanism claim is still licensed, the range needs a re-run (G7) |
| `block_errors.json` | `1c7c0d02…` | executed block error, in-sample on `cov[:16]` | the §3.4.6 illustration | **sound and current; contradicts the illustration (F4)** |
| `operator_ladder_sweep.csv` | `5f62dc21…` | model KL per operator per rung | "model KL ranks SVD ahead on attention" | sound as a direction; **stale build** for absolute KL |
| `probe_28_mlp_group_granularity.py` | `1c7c0d02…` | local error across group widths 8–128 | the 32-channel boundary | **sound** (defence doc: `mlp_group_granularity_defense_2026-12-14`) |

---

## 6. What to put in the methodology, and what not to

The chapter already says "pilot measurement of this study" and "measured as …" in five places without naming
the measurement. That is the actual gap: **the probes exist and are archived, but the manuscript asks the
reader to trust a sentence instead of pointing at an artefact.** Two edits close it without adding a single run.

### 6.1 Cite these six in the text (value-setting probes — they *must* be in the methodology)

| Where | Sentence to add | Probe |
|---|---|---|
| §3.3.3 | "… the 3 % bound is SVD-LLM's calibration-sensitivity figure, applied to the residual; on this model it holds for 11 of the 12 sampled spaces at 128→256 windows (0.19–2.76 %), with `L23.o_input` at 7.03 % reported as the exception." | 19 (`_gate`) |
| §3.3.3 | "A matched-token 512-vs-2,048 arm showed residuals 2.8–15.5 % apart, lower at 2,048, with mixed doubling drift (1.20–7.52 % vs 0.29–9.45 %) on different sampled windows; 512 is kept for cost and the arm is reported as the sensitivity check." | 26 |
| §3.3.2 | "On this model the prefix moves perplexity by 3.5–4.0 and understates KL by up to 0.014 nats, both allocation-dependent." | 25 |
| §3.5.3 | "Measured at 16/64/128 windows of 512 tokens: sign accuracy 0.80/0.93/1.00 for a one-rung move whose mean absolute ΔKL is 0.00145 nats." | 18 |
| §3.6.2 | "Measured at each target before the grid, a 0.5 pp slip is worth 0.011/0.020/0.016 KL and a 0.05 pp slip 0.0011/0.0020/0.0016." | slope probes |
| §3.6.5 | "On the stored per-window vectors: lag-1 0.47–0.50, variance inflation 2.6 at b = 10 (SE ratio 1.61), and a 2-SE effect reaches the three-seed conjunction 14 % of the time — 1.9 % for the two-comparator claim." | `statistics_365` |

### 6.2 One appendix table (the cheapest defence asset in the project)

`Appendix 3.A — Pilot measurements and what they decide`. Columns: *quantity | measurement | value | what it
sets in Chapter 3 | what it does not establish*. Twelve rows, exactly the probe-map rows of §5. A panel that
distrusts a constant turns to that page; a panel that trusts it never reads it. Without it, every constant
reads as arbitrary even though none of the load-bearing ones are.

### 6.3 Do **not** put in the methodology

- **Unit/identity checks** (probe 0, the D1 tolerance probes, the dense round trip): these are tests, not
  method. They belong in §3.4.6's one-sentence list (they are already there) and in the test inventory.
- **Local reconstruction errors** (probe 22, `block_errors.json`): a diagnostic. Promoting them to the
  methodology as evidence for an operator claim would create exactly the in-sample defect the chapter
  correctly disclaims.
- **`probe_20`'s range**: it is a mechanism check on a pre-rebuild database. Cite the mechanism (the search
  can move the split); re-measure the range under G7 before quoting 4.25–17.17 % as a property of the
  current database.

### 6.4 Two runs that would make the defence complete

1. **G7 — KL-backed cross-type confirmation** (already on the freeze gate, ≈10 min): replaces probe 20's
   surrogate-fitness range with a KL result, and lets §3.4.5 quote a current number.
2. **Re-run `statistics_365`'s input on the v4 database** (one 20 % pair, minutes): the per-window structure
   will not change, but every absolute KL in §3.6.5 currently traces to `5f62dc21…`.

---

## 7. The six examples, answered as the proposal defence

Rather than a general Q&A, the six questions the user put are answered as they will be asked.

**"Why 30 %?"**
> Two reasons, both checkable. Coverage: the published training-free low-rank range is 10–30 % of model size
> (ASVD) and 20–80 % (SVD-LLM), so 10/20/30 samples it rather than defining it. Space: at 0.5B a 30 %
> whole-model target is a 41.4 % cut inside the searchable blocks; the next grid point, 40 %, needs 55.2 %
> and consumes about 86 % of the seven-rung MLP ladder with attention pinned at its floor, i.e. it deletes
> the allocation freedom the thesis measures. The ladder reaches 50.6 % whole-model, so 30 % is not the edge
> of what is buildable — it is the deepest budget at which the search still has room.

**"Why 0.5 pp for the band?"**
> Because it is a feasibility envelope, not a comparison rule, and it is set at the width the field itself
> flags: EvoPress marks cells more than 0.5 % off-target. Its cost is measured, not assumed: on the fitness
> split a 0.5 pp slip is worth 0.011–0.020 KL at these targets, which is 1.2–3× the operator effect, and that
> is precisely why comparability is enforced separately at 0.05 pp. The band admits; the margin compares.

**"Why 512-token windows?"**
> Cost, not principle. The field calibrates at the model's maximum context; we deviate and test the
> deviation at matched tokens. The 2,048-token arm gives residuals 2.8–15.5 % apart (lower at 2,048) with
> mixed doubling drift, and it samples different text, so the honest statement is "no clear stability gain
> at 3× the cost", not "no gain". It is reported as a sensitivity check, not hidden.

**"Why 16 windows for the block-error diagnostic?"**
> Because it is a *diagnostic*, and 8,192 tokens is what one block-at-a-time pass over the calibration prefix
> costs (285 s for 960 candidates). It is in-sample by construction, it is stored outside the hashed
> manifest, and nothing reads it — the search's objective is model KL on a disjoint split. The number is
> chosen for cost and labelled as such.

**"Why 2,048 for the test context?"**
> Because it is the model's maximum and the context the field evaluates at: dense Qwen2.5-0.5B gives 17.20
> PPL at 512 and 13.08 at 2,048, and no paper in the corpus evaluates at 512. The whole stream is used
> (146 × 2,048 = 298,862 scored positions) because the 6.8 % prefix understates perplexity by 3.5–4.0 and
> understates KL by up to 0.014, and the bias is not a constant.

**"Why 3 %?"**
> It is the one constant in the chapter with a direct literature number: SVD-LLM reports that changing the
> calibration data (count, seed, source) moves its final performance by "no more than 3 %". We apply that
> figure to the reconstruction residual instead of to final quality, and say so, because the residual is what
> the database stores. The criterion is per-space, with the one failing space named rather than averaged away.

---

## 8. Reproducing the numbers

`./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_value_audit.py` — output (abridged; full text in the
run log):

```
A. Counted-MAC arithmetic
0.5B: whole 493,961,216  blocks 357,826,560 (72.44 %)  lm_head 136,134,656 (27.56 %)
  target -> block reduction: 10%->13.80%, 20%->27.61%, 30%->41.41%
1.5B: whole 1,543,569,408  blocks 1,310,195,712 (84.88 %)  lm_head 233,373,696 (15.12 %)
  target -> block reduction: 10%->11.78%, 20%->23.56%, 30%->35.34%
0.5B 0.05 pp margin = 246,981 MACs = 2.154 head steps = 8.61 quanta
1.5B 0.05 pp margin = 771,785 MACs = 1.963 head steps
0.5 pp band = 2,469,806 MACs = 21.5 head steps = 1.91 MLP rungs
attention credit at 2,048 ctx = 30.4 %
MLP share of block MACs = 87.69 %

D. Ladder as built (manifest 1c7c0d02…)
  MLP rung 1..7: SVD entries 24/24, ranks 682/607/533/458/383/309/234,
                 max |SVD-prune| 0.0059-0.0499 % of block
  attention pairing delta 0 at all 12 rungs; all `pairing_ok` true

B1. probe 19 gate: PASS 11 of 12; passing range 0.19-2.76 %; L23.o_input 7.03 %
    (the non-gate file stores 8 of 12: the three mlp_input residuals are absent)

B2. probe 26: 2048 residual lower in 9/9 spaces (2.80-15.51 % apart);
    doubling drift 512 = 1.20-7.52 %, 2048 = 0.29-9.45 %

B3. probe 16/25/27: dense 13.0763 @2048, 146 windows, 298,862 tokens;
    prefix minus stream dPPL +3.45..+4.04, dKL 0.0000..-0.0145

B4. probe 18: 8192 tok sign accuracy 0.797, 32768 0.931, 65536 1.000;
    mean | one-rung dKL | 0.001448 nats

F1. slopes: target .10/.20/.30 -> band(0.50 pp) 0.01096/0.02042/0.01576,
    margin(0.05 pp) 0.00110/0.00204/0.00158; repairs at 0.05 pp: 8/12/4

F2. statistics: paired analytic SE 0.004736, block-10 SE ratio 1.61;
    iid threshold 0.0093, block-10 threshold 0.0149;
    materiality floors 7.5-13.6x below the block threshold;
    all-3 conjunction at 2 SE = 0.137

E. f61_staged_retimed_t020_s0: 11,249 s = 3.12 h, 4,200 evals, median 0.934 s;
    peak VRAM 9.30 GB alloc / 10.04 GB reserved (profile_10gen: 5.73 GB, limit 8.0);
    36 x 3.12 h = 112 h

C. local executed error, attention:
    rung 1 prune 0.0628 vs svd 0.0963 (prune lower, 1/24 SVD better)
    rung 2 prune 0.1014 vs svd 0.1106 (prune lower, 11/24)
    rung 3 prune 0.1348 vs svd 0.1267 (SVD lower, 19/24)
    rung 4-8: SVD lower in 23-24/24 blocks
```

---

## 9. Corrections, ordered

**Chapter text (no new runs; each is a sentence, not a redesign):**

1. §3.6.1 — delete the rank-collapse clause; replace with the true reason for SVD-only's supporting status
   (the confirmatory family was pre-declared as fixed rule + OBS-only; SVD-only is the same-family
   low-rank control). Do **not** substitute the local-error ranking as the justification.
2. §3.6.2 — replace "0.009 nats" with "≈0.015 nats under the block-10 interval (§3.6.5); 0.009 is the
   i.i.d. comparison". Keep the 10 %-is-hardest conclusion; it strengthens.
3. §3.6.5 — after the 14 % sentence, add: "…and 1.9 % for the two-comparator intersection the confirmatory
   claim requires."
4. §3.4.6 — restrict the illustration to shallow rungs ("at attention rungs 1–2 the executed error ranks
   pruning lower while model KL already favours SVD; from rung 3 both agree"), or drop the example and keep
   the conclusion.
5. §3.3.3 — restate the 2,048 calibration arm as "no clear gain at matched tokens; residual 2.8–15.5 %
   apart, lower at 2,048, on different sampled windows".
6. §3.3.2 — correct the KL sign to "−0.014 to 0" (prefix understates).
7. §3.2.3 — "20 % and above" → "20–80 %"; add "model-size" to the ASVD range; add the ladder-depth sentence
   with its two numbers (41.41 % required at 30 %, 50.57 % envelope).
8. §3.2.3 and §3.6.3 — add the measured price of δ (0.011–0.020 KL) and the 2.15-step/8.6-quanta arithmetic.
9. §3.4.5 — say which tolerance is which: "the achieved pairing residual is ≤0.05 % of a block; a rung is
   admitted if it is below 0.1 %."
10. Table 3.6 / Table 3.9 — mark the 3-seed design as the declared design with adviser sign-off pending
    (E09) and the 8 GB envelope as the *profile* figure, with the staged schedule's recorded 9.30 GB named.

**Before any table is printed:** re-check the peak-VRAM claim on the current schedule (F5) — either the
9.30 GB reading is a WDDM spill artefact that should be stated, or the schedule needs a memory fix before the
grid. This is the only finding here that can invalidate a feasibility claim rather than a sentence.

**Register only:** S07's "float32 factors" → bf16 (F10); E08 and E09 statuses remain as the register has them
(Open / Proposed) — that is correct, and the chapter is what needs the qualifier.

---

## 10. Readiness

- **Aligned with the register?** Yes on every value audited, with one exception in each direction: the chapter
  carries a contradicted rationale (§3.6.1) and the register carries a stale dtype (S07).
- **Defensible at the proposal?** Yes for the constants the user asked about — each has a literature anchor or
  a measured probe, and all reproduce. The three high/medium findings (F1–F3) are about *how the chapter
  describes* its evidence, not about missing evidence.
- **Ready to freeze?** The value set is. The prose is not: F1 is a factual error about the built artefact and
  F2/F3 are quantitative understatements a statistically literate panelist will find.
- **Fix first:** F1. It is the only finding where the chapter asserts something the repository contradicts,
  and it is the reason given for demoting a comparator — i.e. it touches the comparison's fairness, not its
  description. It is also a two-sentence fix.
