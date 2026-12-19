# Chapter 1 — Proposed corrections for alignment with Chapter 3

**Proposal only; no source draft edited.** Apply the wording to the current Chapter 1 Word source once its version is confirmed. The verified standalone text is `C:/Users/joshua/Documents/cruel-angels-thesis/thesis/misc/CSC198_Chapter1_Research_Description_sandbox.pdf`, identical to the repo copy under `docs/misc/` (SHA-256 prefix `8fe525f47da9e746`). The filename says “Research Description,” but page 1 is headed **CHAPTER 1: INTRODUCTION**; §1.3.2 (PDF pp. 6–7) already has **four** objectives. It lists database first and data second; objective 4 already combines measurement and comparison. The separate [restructuring plan](C:/Users/joshua/Downloads/Restructuring-plan-for-Chapters-2-and-3.pdf), pp. 15–17, describes *another*, newer “Research Description” with five objectives in a composite `chap2222.pdf`; that source was not located in the checked thesis folders, Downloads, or attachments. Do not attribute five objectives to the verified sandbox. If the other version is the master, replace its full objective list with the same four items below (merge its measurement and comparison objectives).

## Replace §1.3.2 Specific Objectives

| No. | Proposed manuscript wording | Chapter 3 |
| --- | --- | --- |
| 1 | To gather, prepare, and isolate three mutually disjoint WikiText-2 data splits for estimating activation covariances, scoring candidate models during search, and evaluating the final models on held-out test data. | §3.1 Data Preparation and Split Isolation |
| 2 | To design and construct a versioned offline database of Optimal Brain Surgeon (OBS) structured-pruning and activation-whitened singular value decomposition (SVD) candidates for the attention and multilayer perceptron (MLP) blocks in scope, with paired compression levels and recorded realized multiply–accumulate (MAC) costs. | §3.2 Design and Construction of the Candidate Database |
| 3 | To design and implement EvoHybrid-SLM, a training-free elitist (1+λ) evolutionary search that selects an operator and compression level for each searchable block under whole-model counted-MAC reduction targets of 10%, 20%, and 30%, using model-level forward Kullback–Leibler (KL) divergence from the dense model to the compressed model on the separate search-fitness split, without backpropagation or fine-tuning. | §3.3 Design and Implementation of EvoHybrid-SLM |
| 4 | To evaluate and compare the compressed Qwen2.5-0.5B models against the specified baselines at matched realized whole-model counted-MAC reductions, using held-out WikiText-2 test KL divergence as the primary comparison metric and reporting test perplexity, realized MAC reductions, parameter reduction, serialized checkpoint size, and the resulting per-block compression allocations. | §3.4 Experimental Evaluation and Comparison |

## Companion corrections in the verified draft

### §1.1 Background (PDF pp. 2–3) and §1.3.1 General Objective (p. 5)

Find `specifically Qwen2.5-0.5B`, `five controlled baselines`, and `optimize parameter efficiency`. Replace the study-specific summary and general objective; counted MACs constrain the search, held-out KL evaluates it, and parameter reduction is reported, not optimized as a separate objective. Use **structured OBS pruning**, which covers whole query heads as well as MLP channels. Avoid implying the study establishes an automatic speed, hardware, or quality improvement.

> This study develops and evaluates EvoHybrid-SLM, a training-free framework for choosing between OBS structured pruning and activation-whitened SVD at the block level in Qwen2.5-0.5B. The framework searches over precomputed candidates to minimize model-level KL divergence from the dense model to the compressed model on the search-fitness split, subject to whole-model counted-MAC reduction targets of 10%, 20%, and 30%. Held-out WikiText-2 data are used to test whether this choice preserves model quality better than the specified comparison conditions at matched realized cost.

> The compressed comparators are OBS-only and SVD-only evolutionary searches, a fixed attention-SVD/MLP-OBS rule, two shared-level allocations with budget repair (all-OBS and all-SVD), and random feasible search. The uncompressed model is a separate dense reference rather than a matched-budget competitor.

### §1.2.1 Problem Framing (PDF pp. 3–4)

Find `absorb and replicate the linear contribution` and `they lack an automated, dynamic mechanism`. Delete the dangling drafting fragment and replace the categorical research-gap claim with a testable, literature-scoped one. Leave the detailed mechanism and comparative literature to Chapter 2; do not imply that removing a group preserves its contribution exactly.

> The reviewed work leaves limited controlled evidence on whether searching over both operator identity and compression level for each attention or MLP block improves quality over fixed assignments and single-operator searches at matched realized cost. The two operators investigated here are structured OBS pruning, which removes groups and compensates surviving weights, and activation-whitened SVD, which approximates selected weight matrices with low-rank factors.

### §1.2.2 Specific Research Questions (PDF p. 5)

Find `Compression-Quality Trade-Off`, `Structural Operator Allocation`, and `statistically significant advantage over simpler allocation strategies`. Preserve the three questions, while separating confirmatory comparisons from supporting evidence. Replace the alternating budget sets with **10%, 20%, and 30%** here and throughout.

1. **Compression–quality trade-off.** At matched realized whole-model counted-MAC reduction targets of 10%, 20%, and 30%, does EvoHybrid-SLM preserve the dense model’s output distribution better than the fixed attention-SVD/MLP-OBS rule and the OBS-only evolutionary search, as assessed by held-out test KL divergence? Report held-out perplexity alongside KL.
2. **Structural operator allocation.** How does EvoHybrid-SLM allocate operators and compression levels across attention and MLP blocks by depth, and how do the resulting allocations and attention–MLP MAC split differ from the fixed rule?
3. **Search effectiveness.** How do EvoHybrid-SLM’s fitness trajectories and matched-budget test results compare with the single-operator searches and random feasible search? Report the shared-level allocation controls as supporting references, not as additional confirmatory tests.

### §§1.4–1.5 Significance, Scope, and Delimitations (PDF pp. 7–8)

| Find in the source | Proposed correction |
| --- | --- |
| `Achieves physical storage, parameter, and latency reductions` | “The framework provides a reproducible way to assess whether training-free, block-level compression reduces counted computation and model storage while preserving language-model quality. Deployment latency and throughput are not evaluated in the primary study.” |
| `Target Model Architecture` | “The primary experimental matrix uses Qwen2.5-0.5B. Qwen2.5-1.5B is outside that matrix; any separately reported scale check is descriptive and limited to one budget and one seed.” Do not promise four 1.5B runs in the matrix or report scale-check results that do not exist. |
| `Second-Order Optimal Brain Surgeon (OBS) Structured Channel Pruning` | “OBS structured pruning removes MLP channels or whole query heads; activation-whitened SVD factorizes selected projections. Attention compression is confined to the query and output projections, and MLP compression to the gate, up, and down projections. Key and value projections and the language-model output head stay dense and count toward whole-model cost.” |
| `Experimental MAC Reduction Budgets` | “The adopted targets are reductions of 10%, 20%, and 30% in counted whole-model linear-projection MACs per processed token. Report realized reductions for the whole model and searchable blocks separately. These counts are not direct measures of deployed inference time.” Remove 40% also from the draft notes. |
| `strictly designed and executed under an 8 GB VRAM hardware limit` | “The single NVIDIA RTX 4060 with 8 GB VRAM is the reference setup. Search wall-clock time and peak memory, where recorded, document feasibility rather than deployed inference speed.” Do not infer a validated cluster or claim every engineering trial runs on that reference setup. |
| `The study measures inference latency and throughput` | “Deployed inference latency and throughput, including prefill and decoding, and custom kernel or inference-engine optimization are outside the primary evaluation.” |
| `Zero-shot commonsense QA accuracy` (§1.3.2) | Do not count the benchmarks as the third WikiText-2 split or a primary deliverable. If needed under delimitations: “The adviser-approved zero-shot task subset (ARC-Easy, ARC-Challenge, PIQA, HellaSwag, and WinoGrande) is deferred and does not enter search or the primary evaluation.” |

Keep the existing delimitations on low-bit quantization and gradient-based post-compression fine-tuning. Replace/delete the internal drafting notes headed `Last paragraph in plain language` (PDF pp. 9–10), which retain the obsolete 40% extension and deferred efficiency/zero-shot promises.

## Alignment basis (not manuscript text)

- **Research structure:** attached Chapter 3 PDF (p. 3, Table 3.1) already gives data → database → search → evaluation; the approved attached restructuring prompt maps these to §§3.1–3.4. The external DOCX is the pass-11 edit source, but residual methodological drift in it is not authority. See `docs/thesis/chapter3_revision_log.md`, pass 11, and the accepted decisions below.
- **Scope and matrix:** See `docs/vault/decisions/decision_matrix/02_MODEL_SCOPE_AND_GEOMETRY.md` (S02), `03_MAC_ACCOUNTING.md` (M09), `11_BASELINES_AND_STATISTICS.md` (B03–B10), and `docs/vault/CONTRACT.md` (S02; 1.5B out of matrix). See also `AGENTS.md` for projection scope and counted MACs. The primary matrix has 45 compressed configurations (four stochastic conditions including random search × three budgets × three seeds, plus three constructed conditions × three budgets); the dense reference is separate. Do not add a new `fixed_operator` arm merely because the runner can dispatch it, or restore the withdrawn dynamic-programming baseline.
- **Claims and metrics:** `docs/vault/decisions/decision_matrix/01_RESEARCH_FORMULATION.md` (R03/R05) and `10_EVALUATION.md` (V05/V06, V14/V15, V18). The draft confirmatory family is fixed rule and OBS-only; R05 is still **Proposed** with adviser sign-off owed. Do not imply significant results, equivalence, or an operational cross-budget test in Chapter 1. Leave matching, inference, and the statistical decision rule to Chapter 3.
