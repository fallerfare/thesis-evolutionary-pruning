# Chapter 2 deeper audit — claim-by-claim citation check + source usage

Object: `Chapter2_for_review.pdf` (33 pp., attached copy, 19 Dec 2026) against `prisma_included_studies-4.bib` and the local PDF library `docs/misc/sources/` (40 PDFs, one per bib arXiv ID; all 40 extracted with PyMuPDF). Companion to `Chapter2_audit_2026-12-19.md` (consistency audit). No file was edited.

## Scope and counts

| item | count |
|---|---|
| Bib entries (all with a local PDF) | 40 |
| Bib entries cited at least once in the chapter | 40 / 40 |
| Cited in thematic prose (2.2–2.5) or theory (2.6) | 16 |
| Cited only in Table 2.2 / 2.3 / 2.1.3 (never discussed in 2.2–2.4 prose) | 24 |
| Foundational entries (2.6) all cited in 2.6 | 12 / 12 |
| Substantive prose claims in 2.2–2.5 checked against full text | 31 cited sentences (matrix rows in B plus discrepancies in A) |
| Verdicts (rough) | ~18 supported, 6 partial, 5 misattributed/unsupported/overstated — see A and B |

## A. Discrepancies ranked by severity

### MAJOR

1. **`Zhang et al., 2024` (p. 9) is a dangling citation, and the claim it supports is not in the cited sources.**
   The sentence: "the high rank of fine-tuned language model weight tensors poses a structural limitation to direct matrix factorization, particularly at moderate-to-high compression ratios… (Li et al., 2024; Zhang et al., 2024)".
   The reference list has no Zhang 2024; LoRAPrune is `Zhang et al. (2023)` (arXiv:2305.18403) and **is absent from the bib**. Searching all 40 local PDFs for "high rank" returns only two hits, neither LoRAP nor LoRAPrune nor SVD-LLM (TraceNAS; Adaptive Feature-based Low-Rank). LoRAP (Li et al., 2024) pushes the *opposite* direction for MHA (it reports MHA sub-layers have pronounced low-rank structure and adds a weight to strengthen it); the claim as written is closer to SVD-LLM's motivation ("existing SVD methods fail at high compression ratios"). Either re-attribute to SVD-LLM (Wang et al., 2024) and check the wording, or drop the claim.

2. **40 vs 41 included works; LoRAPrune is in the reference list but in no Table 2.2 category and not in the bib.**
   All prose counts say 40 (p. 3, 5, 6, 7; Table 2.2 sums 10+9+10+6+5 = 40; 31/40 = 77.5%). The printed list "Studies included in the systematic review" has 41 entries — the extra is `Zhang, M., Shen, C., … LoRAPrune` (p. 30). The bib has the other 40. Decide inclusion: if excluded, delete the list entry and the dangling citation in item 1; if included, add it to the bib and to a Table 2.2 category and change 40 → 41 everywhere (PRISMA counts: 34+6 and the "1,416 → 40" chain would become 41 from full-text stage onward).

3. **ZipLM is credited with a claim it does not make, and the mechanism sentence is only half right.**
   p. 11–12: "hardware-aware post-training frameworks such as ZipLM iteratively prune attention heads and FFN channels by mapping second-order saliency metrics against empirical lookup tables, confirming that non-uniform layer profiles maximize throughput on target execution hardware (Kurtić et al., 2023)".
   ZipLM (full text, §3): does iteratively remove components, uses saliency and a latency table — but the paper is *training-aware* (iterative prune + fine-tune/distil), not "post-training", and the sentence implies the saliency is mapped against tables; the lookup table in ZipLM is a **latency** table for a target runtime, not a table for saliency. Nothing in ZipLM "confirms that non-uniform layer profiles maximize throughput"; that is not a theorem or an experimental claim there.
   Fix: "ZipLM iteratively prunes attention heads and FFN channels using second-order saliency and a latency lookup table for the target runtime, trading accuracy for measured throughput (Kurtić et al., 2023)."

4. **"error accumulation across network depth" attribution is not in the three cited sources (p. 9).**
   Claim: "layer-wise compression may incur error accumulation across network depth, necessitating subsequent parameter compensation or computationally expensive post-hoc fine-tuning to recover lost model capacities (Kurtić et al., 2023; Wang et al., 2024; Yao & Gultepe, 2026)."
   "error accumulation" appears in only four local PDFs (Thoma, Olica, SlimGPT, Týr) — **none of the three cited**. ZipLM says removal of large structures "quickly leads to severe accuracy degradation, from which it is often difficult to recover even with extensive finetuning" (§3), which supports "expensive post-hoc fine-tuning" but not "error accumulation" or "layer-wise… across depth". SlimGPT (Ling et al., 2024, already in the list as "Layer-wise … error accumulation") is the natural citation: its abstract says it "explore[s] the limitations of layer-wise pruning from the perspective of error accumulation". Re-cite to Ling et al. (2024) and Týr/Thoma as appropriate.

5. **ASVD "up to 30%" boundary is overstated (p. 9).**
   Claim: "can preserve model fidelity at moderate compression ratios of up to 30%, substantial performance degradation may occur at compression ratios of 40% and beyond… (Yuan et al., 2023; Li et al., 2024; Wang et al., 2025; Yao & Gultepe, 2026)."
   ASVD's own abstract says it "can compress a network by 10%-30%" (its achieved range, not a fidelity boundary); LoRAP's table shows PPL rising sharply between 30% and 40% (Alpaca PPL 24.94 → 42.60), so "degradation at 40% and beyond" is supported by LoRAP; SVD-LLM V2 and SPQ report 20/40/60% grids rather than a 30% boundary. The sentence mixes a "range achieved" fact with a "fidelity threshold" claim. Soften to "evaluations are typically reported up to 30%, with degradation reported at 40% and beyond (LoRAP; ASVD; SVD-LLM V2; SPQ)".

### MODERATE

6. **"rigid block-level assignments… disagreement" paragraph (p. 8) cites three sources, none of which argues about rigid block assignment per se.**
   "(Reda et al., 2025; Sieberling et al., 2024; Wang et al., 2025)". EvoPress argues against independent per-layer error assumptions and for non-uniform levels; LLM-Sieve against fixed uniform pruning ratios; SVD-LLM V2 against uniform per-layer SVD truncation. None is about "block-level operator assignment" (the LoRAP/SPQ fixed-rule question). The paragraph's point is better cited to the sources it actually uses (EvoPress; LLM-Sieve; SVD-LLM V2) or to LoRAP/SPQ themselves; as written it reads as three searches disagreeing about a question they do not address.

7. **"First" / "Second" / "Third" methodological-gap sentences (p. 10) are gap claims with permissions, not checkable claims** — they restate the review; the citations are examples of "within a predetermined modality". Acceptable, but "Yuan et al., 2023" is a decomposition method, not an allocation methodology, so "existing sensitivity-aware allocation methodologies … (Yuan …)" stretches the word "allocation". (Yuan proposes sensitivity-based rank search — actually allocation — OK; leave as note.)

8. **"Table 2.2 Hybrid category" mixes two different things and misses one member.** Wang 2019 (rank-one factorization during training), LoSparse (low-rank + sparse sum), LPAF (prune then factorize), LoRAP (operator per sub-layer type), SPQ (operator per sub-layer type), Olica (low-rank residual calibration), FlexiGPT, Barker (sparsity formats per sublayer), Yang (MoE pruning + low-rank). "these studies combine structured pruning with low-rank decomposition, either as a composite or sequential representation or by assigning each operator to a fixed sub-layer type; one selects among sparsity formats per layer under a resource budget." That sentence is defensible for all but **Wang 2019**, which is purely low-rank factorization during training (no structured pruning of the kind compared here) — its presence here was already flagged in the consistency audit as "not LLM-era". Minor.
   Same table, Table 2.3 places LoSparse under "Fixed Block-Heuristic Rules", contradicting its Table 2.2 Hybrid placement.

9. **EvoPress "across LLaMA and Mistral architectures" (p. 11).** EvoPress evaluates Llama 2/3, Mistral, and Phi. Not wrong but incomplete — add Phi or say "including LLaMA and Mistral". Minor.

10. **"proving that non-uniform depth pruning, unstructured sparsity, and dynamic bitwidth allocation achieve state-of-the-art perplexity retention" (p. 11)** — EvoPress says SOTA for depth pruning, unstructured sparsity, and quantization with dynamic bitwidths on Llama/Mistral/Phi; "perplexity retention" is accurate. Supported.

11. **LLM-Sieve "genetic algorithms effectively discover matrix-specific pruning levels, exposing highly uneven distributions of task-relevant knowledge" (p. 12)** — supported by LLM-Sieve's abstract (verbatim close).

12. **"LoRAP implements non-uniform parameter allocation among individual MHA weight matrices according to their respective low-rank properties" (p. 8)** — supported ("allocate more parameters to weight matrices with poorer low-rank property").

13. **"SPQ … variance-retained SVD for attention projections and activation-driven structured neuron pruning for MLP … alongside post-training quantization across linear layers" (p. 8)** — supported by SPQ abstract. "This separation is intended to maximize parameter reduction whilst preserving floating-point accuracy prior to quantization" — SPQ does not say "prior to quantization" is the purpose; it says each component targets a source of inefficiency. Partial — reword to "to target each source of inefficiency separately".

14. **GPTQ/SparseGPT "incorporating input and curvature information … more informed than weight magnitude" (p. 13)** — plausible; GPTQ "based on approximate second-order information" ✓; SparseGPT uses a Hessian-like approximation ✓. Supported.

15. **"SparseGPT applies approximate second-order information to large-scale one-shot weight pruning"** ✓ supported.

16. **"Kurtić et al., 2022 (OBS-BERT), SlimGPT, LLM Surgeon (KFAC), SVD-Surgeon, OBD-LLM" descriptions** — matched abstracts. Supported.

17. **"Layer-wise compression may incur error accumulation… (Kurtić 2023; Wang 2024; Yao 2026)"** — see item 4. Misattributed.

18. **"ZipLM second-order saliency … lookup tables … non-uniform maximize throughput"** — see item 3. Partial/misattributed.

19. **2.6 theory citations** — all 12 foundational sources cited at least once; formulas standard (OBS saliency/update, Eckart–Young, KL, bootstrap). No discrepancy found. One imprecision: §2.6.6 calls EvoPress's procedure "multi-fidelity selection"; EvoPress names it "multi-step selection" (same mechanism) — terminology note.

## B. Claims supported (evidence, verbatim from local PDFs)

| claim (page) | cite | source sentence |
|---|---|---|
| ASVD attention more resilient than MLP; layer sensitivity varies (p. 9) | Yuan 2023 | "we find that weights in Multi-Head Attention layers tend to be more resilient to decomposition compared to those in Multi-Layer Perceptron layers"; "Higher Sensitivity in MLP Layers" |
| SVD-LLM truncation-aware whitening + sequential update (p. 9, 13) | Wang 2024 | "SVD-LLM incorporates a truncation-aware data whitening technique… adopts a parameter update with sequential low-rank approximation to compensate" |
| SVD-LLM V2 heterogeneous per-matrix ratio + loss-optimized truncation (p. 9) | Wang 2025 | "assign a unique compression ratio to each weight matrix… loss-optimized weight truncation" |
| LoRAP MHA weighted SVD, FFN channel pruning, non-uniform MHA allocation (p. 8) | Li 2024 | "For the MHA sub-layer, we propose an input activation weighted singular value decomposition…"; "allocate more parameters to weight matrices with poorer low-rank property"; "For the FFN sub-layer… structured channel pruning" |
| LoSparse = sum of low-rank and sparse (p. 8, 12) | Li 2023 | "approximates a weight matrix by the sum of a low-rank matrix and a sparse matrix" |
| LPAF prune-then-factorize sequence (p. 12) | Ren 2023 | "first-order UP is executed prior to MF"; LPAF "sequential framework" |
| EvoPress (1+λ), level-switch, KL objective, convergence, non-monotonicity (p. 11, 14) | Sieberling 2024 | "elitist evolutionary algorithm, the (1+λ)-EA"; "we measure the Kullback–Leibler (KL) divergence"; "pruning a model further may even significantly recover performance"; "linear fitness function… maximized in expected O(k(n−k)/λ) generations" |
| DarwinLM level-switch + training-aware multi-step (p. 11) | Tang 2025 | "level switch mutation"; "training-aware multi-step selection" |
| LLM Surgeon KFAC (p. 13) | Ouderaa 2024 | "scaling up the block-diagonal Kronecker-factorized approximations to the empirical Fisher" |
| SVD-Surgeon singular-value update (p. 13) | Safari 2026 | "closed-form update of the retained singular values" |
| OBD-LLM second-order low-rank (p. 13) | Li 2026a | "studies the decomposition problem… utilizing second-order Hessian information" |
| LLM-Sieve genetic algorithm (p. 12) | Reda 2025 | "adaptive pruning via a genetic algorithm… discovers matrix-specific pruning levels… uneven distribution of task-relevant knowledge" |
| Týr-the-Pruner uses evolutionary search (Table 2.2 category) | Li 2025 | "We use evolutionary search [22] to solve this optimization problem" |
| Self-Pruner (Huang 2025) evolutionary (Table 2.2 category) | Huang 2025 | "Self-Pruner leverages LLMs to autonomously execute the entire evolutionary search process" |
| Shen 2024 evolution-based (Table 2.2) | Shen 2024 | "an evolution-based algorithm is applied to globally search an efficient subnet" |
| GPTailor zero-order search (Table 2.2) | Su 2025 | "zero-order optimization problem, adopting a search space that supports… layer removal…" |
| Barker HSP selects one option per sublayer under budget (2.1.3, Table 2.2) | Barker 2026 | "a global solver selects one option per sublayer to minimise proxy pruning loss under a resource budget" |

## C. Which sources were not used / under-used in Chapter 2

**All 40 bib entries are cited at least once. None is uncited.** But 24 of the 40 appear **only** in the Literature Mapping table (Table 2.2) — and four of those also get a name-drop in 2.1.3 — and are **never discussed in the thematic sections 2.2–2.4**, although §2.1 says "The selected studies form the basis of the thematic analysis in Sections 2.2 to 2.5."

Table-only (24): Ali 2026; Barker 2026 (also 2.1.3); Goel 2026; He & Lin 2025; Huang W 2025; Huang X 2026; Ji 2024; Kurtić 2022 (OBS-BERT); La 2026 (also 2.1.3); Li 2025 (Týr); Li 2026b (SliMOO); Ling 2024 (SlimGPT); Malettira 2026; Ponce 2025; Sarah 2024; Shen 2024; Smith 2025; Su 2025; Su 2026; Sukthanker 2024; Thoma 2026; Wang 2019 (also 2.1.3); Wu 2025; Yang 2024 (also 2.1.3).

Notable under-use:
- **SlimGPT (Ling 2024)** is the natural source for the "error accumulation across layer-wise pruning" claim the chapter currently mis-cites (item 4).
- **LLaMA-NAS, GeLaCo, EvoP, SliMOO, Týr, Search-for-Efficient, Sub-Network search** are the ten "evolutionary" studies in Table 2.2, but §2.3 discusses only EvoPress, DarwinLM, ZipLM, LLM-Sieve (+ LoSparse/LPAF hybrid).
- **OBS-BERT (Kurtić 2022)** is the original group-OBS structured pruning work and is the direct ancestor of §2.6.4 but is never mentioned in the text.
- **SlimGPT + SVD-Surgeon + OBD-LLM** are the only "second-order low-rank" cluster; SVD-Surgeon/OBD-LLM get one sentence in §2.4, SlimGPT none.
- **Wang 2019** is the sole pre-2022 work and is discussed only in 2.1.3.

Also uncited in Chapter 2 though referenced in the chapter's own text: **Page et al. (2021)** PRISMA 2020 statement (named on p. 1, absent from ref list); **LoRAPrune** (in list, not in bib/Table 2.2, dangling cite).

## D. What checks out
- 40/40 bib entries cited; 12/12 foundational cited in §2.6.
- All 21 distinct sources behind the 34 checked sentences have a local full-text PDF and were read at full text (not abstract-only).
- All Table 2.2 category counts and the PRISMA arithmetic (see consistency audit) are correct.
- No citation was found to be *contradicted* by its source except the wording of item 1 (Zhang 2024) where the source is silent, and item 3/4 where the source says something adjacent but not the claim as worded.

## E. What was not checked
- The exact sentence-level support of the 24 Table-2.2-only works beyond their abstracts (category classification only).
- The 12 foundational references beyond standard-knowledge spot checks (no local PDFs for most: Vaswani, Hassibi–Stork, Eckart–Young, Beyer–Schwefel, Kullback–Leibler, Efron–Tibshirani, Künsch, Politis–Romano, Holm, Ainslie, Qwen).
- Claims in §2.1 about the search procedure itself (counts re-added in the consistency audit).

## Suggested order of work
1. Item 1–2 (Zhang 2024 / LoRAPrune / 40-vs-41) — decide inclusion first, everything else follows.
2. Item 3–4 (ZipLM and error-accumulation re-attribution; SlimGPT is the missing source).
3. Item 5–6 wording of the compression-range and "disagreement" paragraphs.
4. Fill the 24 table-only studies into §2.3 or soften the §2.1 "basis of the thematic analysis" sentence.
5. Add Page et al. (2021).
