# Chapter 1 significance and research-gap audit — can the question stand without method uniqueness?

**Date:** 2026-12-21 · **Type:** chapter-vs-literature audit of the significance argument (Ch. 1 §1.2.1 gap, §1.4 significance), against register R01/R02/R05/R07/R08/R12 and the review corpus. Companion to `Chapter1_formulation_audit_2026-12-21.md` (that audit covers contract drift; this one tests the *significance strategy*). No file edited.

## 1. Objection tested

The working principle for this audit:

> Importance must be established by showing that the underlying question matters and that existing literature
> does not convincingly answer it. Where existing studies have answered it, the gap must be reconsidered, not
> re-worded more narrowly. Methodological uniqueness is not a significance argument.

The current defense does the opposite. R07 and `methodology_audit_2026-12-10` §G.2 define the gap as a conjunction of six qualifiers ("structural", "MAC-reducing", "discrete per-block", "search variable", "exact whole-model counted-MAC budget", "model KL", "attention/MLP granularity"). §G.2 calls each qualifier "load-bearing" because it "excludes a real paper". That is a priority claim, not an importance claim: it answers *has anyone used this exact conjunction?*, which a panel can answer with "no, but the pieces are known and here is the neighbor you missed." If the thesis's contribution is the conjunction, the contribution shrinks every time a reader finds a neighbor.

## 2. Verdict

1. **The current significance section does not have a significance argument.** It has a scope definition (R07) and a set of forward-stated results (§1.4: "Demonstrates…", "enables high-fidelity deployment"; already F7 in the formulation audit). It should be rewritten from the decision the study informs, not from the qualifier conjunction.
2. **Three claims the thesis might lean on are already answered** by existing literature and must be conceded, not cited as open: (i) a fixed hybrid (attention low-rank + MLP pruning) beats single-operator compression at matched nominal ratios; (ii) non-uniform/evolutionary level allocation beats uniform within one operator family; (iii) per-module operator selection (low-rank vs sparse) and per-block heterogeneous-alternative search both exist in adjacent regimes. Details in §3.
3. **One question remains genuinely unanswered and worth asking**, and it is a controlled-attribution question, not a "new framework" claim: *at matched realized whole-model counted-MAC budgets and without recovery fine-tuning, does searching each attention/MLP block's operator identity between structured OBS pruning and whitened SVD add anything over searching compression levels under the field's fixed attention-SVD/MLP-prune assignment — and where (block type, depth, budget) does it matter?* No direct study was found in the 40-study review (search date 11 Dec 2026) or in the targeted check run on 2026-12-21 (§4).
4. **The significance argument must survive a negative result.** The register's honest expectation (R06) is that pruning wins most blocks. The thesis's importance therefore cannot depend on a positive result. The decision-value and confound arguments in §5 do survive it; that is why they, not the qualifiers, should carry §1.4.
5. **Ceiling:** this is a relevant, bounded, defensible undergraduate-thesis question. It is not a field-defining problem, and the chapter should not claim to solve efficient deployment. The defensible claim is "controlled evidence on an untested premise the field's methods rely on, in a regime the field says is open."

## 3. What the literature already answers (concede these first)

| # | Claim | Status | Evidence (verified this session unless marked) | Consequence for the thesis |
|---|---|---|---|---|
| 1 | A fixed hybrid rule (attention: low-rank SVD; MLP: pruning) beats single-operator compression | **Answered, with scope caveats** — but at nominal compression ratios, not counted MACs, and without holding level allocation fixed | SPQ (Yao & Gultepe, LREC 2026, arXiv:2602.18420): variance-retained SVD on attention, activation neuron pruning on MLP, quantization; "at matched compression ratios, SPQ outperforms individual methods (SVD-only, pruning-only, or quantization-only) in perplexity". LoRAP (Li et al., ICML 2024, arXiv:2404.09695): activation-weighted SVD on MHA + gradient-free FFN channel pruning + a parameter-allocation scheme for MHA ranks; "superior to previous structured compression rivals under multiple compression ratios" (local PDF p.1). LoSparse (Li et al., ICML 2023): composite low-rank+sparse beats uniform pruning | Do **not** claim "hybrid > single-operator" as the gap. The RQ1 contrast vs OBS-only is at most a cleaner replication with different operators; it does not carry the thesis |
| 2 | Non-uniform / evolutionary level allocation beats uniform allocation **within one operator family** | **Answered** | EvoPress (Sieberling et al., ICML 2025, arXiv:2410.14649) searches layer/block levels within a technique and reports SOTA across structured pruning, sparsity and quantization. DarwinLM (Tang et al., COLM 2026, arXiv:2502.07780) searches structured pruning levels; SVD-LLM V2 (arXiv:2503.12340) allocates ranks; ZipLM (arXiv:2302.04089) allocates structured pruning by hardware cost | RQ3 vs uniform/random is supporting evidence only (the register already says this). Do not present "search > uniform" as a contribution |
| 3 | Per-module operator selection between low-rank and sparse is new | **Concept already exists in adjacent regimes** | LS-PRISM (Tao et al., *Neural Networks* 192:107909, 2025; PubMed 40749310): per-matrix low-rank approximation where it helps, unstructured pruning on the rest, adaptive ranks, optional LoRA; 2.5B model, up to 12% parameter reduction (parameter/storage budget, not MACs). Toulaoui et al., *SN Computer Science* (2026), DOI 10.1007/s42979-026-05056-8: metaheuristic search over SVD + unstructured pruning, layer-specific parameters, general DNNs | Cite both. They do not answer the LLM structural/MAC question, but they destroy any claim that choosing operators per module is itself novel. LS-PRISM is already R08; the 2026 metaheuristic paper is outside the PRISMA corpus and must be added in Ch. 2 |
| 4 | Per-block search over heterogeneous alternatives (including pruned and low-rank MLPs) is new | **Exists, but training-based** | Puzzle (Bercovich et al., arXiv:2411.19146 v5, 2025): blockwise distillation + mixed-integer NAS; 6 attention × 9 FFN alternatives per layer (GQA head counts, reduced intermediate widths, linear/no-op), hardware-constraint objective. Block-replacement follow-ups add a low-rank MLP alternative and study Qwen2.5-0.5B–7B (arXiv:2611.35558; arXiv:2611.07487); SubFit (arXiv:2606.02559) selects attention/FFN submodules non-contiguously post-training with fitted residual bypasses | Ch. 2's sentence "None was found that lets a search choose between …" (`Chapter2.md:63`) is true only inside the review's inclusion criteria, which exclude training-derived structure (E2, `Chapter2.md:29`). It must be bounded ("among the 40 included studies") and these excluded neighbors named in prose. Otherwise a panelist who knows Puzzle reads the gap claim as false |
| 5 | The field considers joining compression families in one search space open | **Stated by the field itself** | EvoPress, conclusions p.9 (local PDF, verified): "Interesting directions we did not investigate are 1) combining different compression approaches into the same search space, and 2) finer-grained structured pruning." | Usable warrant that the direction is recognized as open. It is a direction, not proof that the answer matters; pair it with §5 |

## 4. What remains genuinely unanswered

> At matched, **realized whole-model counted-MAC** budgets, **without recovery fine-tuning**, does searching each
> attention or MLP block's **operator identity** between OBS structured pruning and activation-whitened SVD add
> quality over (a) searching only compression levels under the fixed attention-SVD / MLP-prune assignment and
> (b) an OBS-only search — and **where** (block type, depth, budget) does operator identity matter?

Why none of the §3 entries answers it:

- **SPQ / LoRAP** fix the operator assignment and vary allocation, quantization, rank allocation or recovery at the same time, under nominal ratio/memory budgets. Their gains cannot be attributed to operator identity rather than to level allocation; that attribution is exactly what the `fixed_operator` arm (operators pinned, levels searched; B04) isolates.
- **LS-PRISM** chooses per matrix by a greedy retain-if-it-helps rule; its second operator is *unstructured* sparsity (no counted-MAC reduction), its budget is parameters/storage, and it uses optional LoRA. It cannot tell us whether per-block operator search helps under a structural MAC constraint.
- **Puzzle / block-replacement work** bakes distillation and recovery training into the method and searches architectures under hardware/latency constraints; the thesis is training-free, scores candidates by pre-recovery model KL, and treats the operator pair as fixed published operators. Also, arXiv:2611.35558 found that pre-recovery KL can mis-order block-replacement candidates, which is a separate selection-validity question and does not test this contrast.
- **EvoPress / DarwinLM / SVD-LLM V2 / ZipLM** restrict the search space to one operator family by construction.
- **LoSparse / LPAF / global rank-and-sparsity (ICLR 2026)** compose low-rank and sparse *within* a matrix or in sequence; the operator is not a per-block choice between two distinct structural operators.

Search status: no direct study identified. Sources checked: the 40 included studies as summarised in `docs/thesis/evohybrid-revision/Chapter2.md:55–63, 101–123` (search last run 11 Dec 2026); `docs/audit/methodology/methodology_audit_2026-12-10.md` §G.1–G.2; local PDFs (LoRAP, EvoPress) and abstracts (SPQ, LS-PRISM, Puzzle, block-replacement follow-ups, Toulaoui et al., LowRankArena); targeted web searches on 2026-12-21. This is not an exhaustive systematic search — state it as "no direct study found in the review corpus or the targeted check", not "none exists".

## 5. Why the remaining question matters (the argument for §1.4)

- **W1 — Decision value, either outcome.** Every hybrid pipeline must decide, per attention/MLP block, whether to prune or factorize. Published practice decides by architectural convention (SPQ, LoRAP); the search is cheap and training-free. A positive result maps where the convention leaves quality on the table; a negative result validates the convention and bounds how much operator search is worth. A clean negative is a result (R06), not a failed thesis — this is the test a good question passes.
- **W2 — The existing evidence is confounded.** Hybrid methods vary assignment and allocation together; search methods hold the operator family fixed and vary allocation. No published training-free study varies both with a control that pins one. So the field's implicit claim that operator assignment matters rests on confounded comparisons — an important thing to know before building more hybrid recipes.
- **W3 — The field names the direction open.** EvoPress's authors list "combining different compression approaches into the same search space" as a direction they did not investigate (p.9). This is the strongest external warrant that the question is live, and it is independent of our method.
- **W4 — Budget accounting changes the comparison.** "Matched compression ratio" means different things across the literature (parameters, storage, memory, FLOPs/MACs; whole model vs blocks). LowRankArena (arXiv:2608.26389, Aug 2026) documents that standardizing budgets and protocols changes method rankings and that nominal savings transfer weakly to end-to-end speed. At Qwen2.5-0.5B, `lm_head` is 27.56% of counted whole-model MACs (fixed), so a 20% whole-model target requires 27.61% block-level reduction — a whole-model counted-MAC constraint is substantively different from a block-level or parameter-ratio budget.
- **W5 — Setting (secondary, use modestly).** The fixed-rule evidence (SPQ 7B, LoRAP 7B-class, Puzzle 49B–70B) comes from much larger models; the review's own comparison table records no sub-1B calibration in the compared work. The thesis tests the convention at 0.5B, the regime where training-free compression is most usable on constrained hardware. Do not turn this into a scaling claim (1.5B is outside the matrix).

**What the thesis is not (must appear in Ch. 1, per the register notes):** not a new operator, not a new search algorithm, not a theory; not a deployment-latency or throughput claim; not a claim that one operator pair at 0.5B settles the field. The three disclaimers are already required by the register and belong next to the contributions, not in a footnote.

## 6. Honest ceiling and fallback

- **Ceiling.** A bounded empirical/validation question at one model scale, one operator pair and three budgets. It is adequate for an undergraduate thesis. It is not "solves efficient LLM deployment" and should not say "fundamental limitation" (already flagged, F2/F8).
- **If the examiner treats SPQ/LoRAP + LS-PRISM as already decisive:** the remaining contribution is still present but thinner — controlled attribution (fixed-operator control) under exact realized MACs, in the training-free regime, with an exception map. Say that plainly rather than defending uniqueness. If the adviser judges this too thin, the question should be reconsidered with new evidence, not re-worded; the only in-scope strengthening available without a design change is to make the budget-accounting contrast (W4) an explicit secondary result using the existing arms.
- **Not recommended as a rescue:** adding more qualifiers ("first", "no published work treats X as Y under Z") — that is the move this audit finds indefensible.

## 7. Proposed replacement text

### §1.2.1 gap paragraph (replace the categorical claim and the "limited controlled evidence" sentence)

> Hybrid compression methods assign operators by architecture — attention projections are factorized and MLP
> channels are pruned — and report improvements over single-operator compression at matched nominal compression
> ratios (SPQ; LoRAP). Search-based methods instead optimize compression levels across blocks within one operator
> family (EvoPress; DarwinLM). Both lines leave the operator assignment itself untested under a matched compute
> budget: in the hybrid methods the assignment is fixed and changes together with level allocation, quantization
> or recovery training, while in the search methods it lies outside the search space. Per-module operator
> selection has been studied with unstructured sparsity under parameter budgets (LS-PRISM), and training-based
> block-replacement search selects among heterogeneous per-block alternatives with distillation (Puzzle); neither
> isolates the choice between two training-free structural operators at matched counted MACs. EvoPress's authors
> name combining compression approaches in one search space as a direction they did not investigate. This thesis
> therefore asks whether, without recovery fine-tuning, searching the operator identity of each attention or MLP
> block between OBS structured pruning and activation-whitened SVD adds quality over searching levels under the
> fixed attention-SVD / MLP-prune assignment, and where in the network and at which budgets it does.

### §1.4 significance (replace "Demonstrates…", "enables high-fidelity deployment", and the latency sentence)

> The study addresses a decision that every hybrid compression pipeline makes: whether each attention or MLP
> block should be pruned or factorized. Published methods settle it by architectural convention, and search-based
> methods keep the operator family fixed, so the convention has not been tested against a matched-budget search.
> Because the convention is cheap and already deployed, the study is informative whichever way the answer goes.
> If a searched per-block assignment improves on the fixed assignment at matched realized MACs, the allocation
> map shows where the convention leaves quality on the table and at which budgets; if it does not, the convention
> is validated and the value of searching operator identity is bounded. The comparison is controlled: operator
> switches are cost-matched to within 0.05% of a block, budgets are enforced on realized whole-model counted MACs,
> and the fixed-operator contrast holds the operator assignment fixed while searching levels. Held-out KL
> divergence is the primary metric; perplexity, parameter reduction, serialized size and the allocation map are
> reported alongside. Deployment latency and throughput are not evaluated in the primary study.

## 8. Register / review edits this implies (propose to the adviser; do not silently apply R07)

- **R07 (adviser-accepted 2026-12-13):** keep the qualified string as a *scope definition* for what the study measures; stop using §G.2's "every qualifier excludes a real paper" as the significance basis. Add the confound/untested-premise wording from §4 as the gap's rationale. This is a change to an accepted row, so it needs the same sign-off; bring it with the R05 and contributions-list questions already queued in the formulation audit.
- **R08:** already requires LS-PRISM; add the 2026 metaheuristic hybrid paper (Toulaoui et al.) and the training-based block-replacement neighbors (Puzzle; arXiv:2611.35558; arXiv:2606.02559) to the prior-art table, flagged as outside the PRISMA E2 inclusion criterion.
- **Ch. 2 (`Chapter2.md:63`, `:107–111`, Table 2.3):** bound "None was found" to the 40 included studies; add one sentence naming the excluded training-based work; consolidate Gap 1 and Gap 2 (currently two wordings of the same operator-as-search-variable point) and keep Gap 3 as the controlled-comparison gap.
- **R05 (Proposed):** consider making the fixed-operator arm the primary confirmatory contrast and OBS-only the replication, since §3 row 1 shows single-operator hybrid evidence already exists. This is already the R02-vs-R05 tension logged in the formulation audit §7.
- **Ch. 1 §1.4 and §1.2.1:** apply the replacements above; they also close F2, F7 and the causal-gap paragraph of F8 in `Chapter1_formulation_audit_2026-12-21.md`.

## 9. Defence question bank (short)

1. **"SPQ and LoRAP already combine SVD and pruning. What is new?"** — Concede the evidence: they show a *fixed* hybrid beats single-operator compression at matched nominal ratios. They cannot attribute the gain to the operator assignment because allocation, quantization or recovery change with it. Our fixed-operator arm holds the assignment fixed and searches levels; the hybrid arm searches the assignment too. **Not** "no one has combined them".
2. **"LS-PRISM / Puzzle already select operators per module or block."** — Concede the concept. LS-PRISM uses unstructured sparsity (no counted-MAC reduction), per-matrix greedy selection, a parameter budget and optional LoRA. Puzzle and block-replacement NAS require blockwise distillation/recovery and search hardware architectures; they are excluded by our PRISMA criterion E2 and are now cited in Ch. 2. Neither isolates training-free OBS-vs-whitened-SVD by model KL under a counted-MAC budget.
3. **"Why is this important?"** — Because it tests a convention the field uses, on evidence the field has not controlled; because EvoPress's authors name this direction open; because the answer (including a negative) changes what practitioners do; because whole-model counted-MAC budgets are not the same comparison as nominal parameter ratios. Do not answer "nobody has done exactly this".
4. **"What if the search just rediscovers attention-SVD/MLP-prune?"** — Then the result is the first controlled, budget-matched validation of the field's hand rule plus a per-block exception list: a validation result reported as such (R06), not a failed thesis.

## 10. Sources checked (2026-12-21)

- Repository: `docs/thesis/evohybrid-revision/Chapter2.md:55–75, 101–123`; `docs/audit/methodology/methodology_audit_2026-12-10.md` §G (lines 410–458); `docs/vault/decisions/decision_matrix/01_RESEARCH_FORMULATION.md` R04–R12 (lines 12–20); `docs/audit/chapter1/Chapter1_formulation_audit_2026-12-21.md` F2/F6/F7; `docs/misc/sources/EvoPress-…2410_14649.pdf` p.9 (quote verified from the PDF text layer); `docs/misc/sources/LoRAP-…2404_09695.pdf` p.1.
- Web (abstracts/DOI pages, verified 2026-12-21): SPQ arXiv:2602.18420 (LREC 2026); LS-PRISM DOI 10.1016/j.neunet.2025.107909 / PubMed 40749310; Puzzle arXiv:2411.19146 v5; arXiv:2611.35558; arXiv:2611.07487; arXiv:2606.02559; Toulaoui et al. DOI 10.1007/s42979-026-05056-8; LowRankArena arXiv:2608.26389; EvoPress arXiv:2410.14649 (quote confirmed against the local PDF).
- Not done: full-text reading of every one of the 40 review studies (the corpus and its exclusion counts are taken as recorded in Ch. 2); exhaustive patent/preprint search; no claim that the remaining question is unanswered outside the sources listed.
