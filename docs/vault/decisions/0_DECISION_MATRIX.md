# **Thesis Decision Matrix**

**EvoHybrid-SLM — Methodological Decision Register**

Status definitions:
- Decided
    Established methodological commitment.
- Selected direction
    Approach chosen, but implementation details remain.
- Proposed
    Suggested configuration awaiting confirmation.
- Empirical validation
    Requires preliminary experiments or measurements.
- Adviser approval
    Requires explicit approval before inclusion in the formal scope.
- Open
    No final decision yet.

## **I. Research formulation and scope**

|ID|Decision|Current decision / direction|Status|
|---|---|---|---|
|R01|Primary research problem|Adaptive operator allocation under matched MAC budgets|Decided|
|R02|Primary research question|Whether hybrid evolutionary selection improves compression-quality trade-offs|Decided|
|R03|Research objectives|RQ1: comparative performance; RQ2: allocation patterns; RQ3: search effectiveness|Decided|
|R04|Primary model|Qwen2.5-0.5B|Decided|
|R05|Compression operators|OBS structured pruning and whitened SVD|Decided|
|R06|Compression targets|Attention and MLP blocks|Decided|
|R07|Search decision variables|Operator identity and compression level per block|Decided|
|R08|Search objective|Model-level KL divergence|Decided|
|R09|Search constraint|Matched total MAC budget|Decided|
|R10|Search optimization|Elitist (1+λ) evolutionary strategy|Decided|
|R11|Fine-tuning|No backpropagation or fine-tuning inside search|Decided|

## **II. Compression methodology**

|ID|Decision|Current decision / direction|Status|
|---|---|---|---|
|C01|OBS methodology|Second-order structured pruning|Decided|
|C02|OBS compensation|Closed-form weight compensation|Decided|
|C03|Uncompensated OBS variant|Include as an ablation|Decided|
|C04|SVD methodology|Truncation-aware low-rank factorization|Decided|
|C05|SVD whitening|Cholesky-based activation whitening|Decided|
|C06|Curvature information|Input-activation covariance for both operators|Decided|
|C07|Output-space curvature|\(G=I\)|Decided|
|C08|Gradient-based curvature|Excluded from primary methodology|Decided|
|C09|Candidate generation|Offline candidate database|Decided|
|C10|Candidate metadata|Store operator, compression level, representation, MAC cost, and local reconstruction error|Decided|
|C11|Candidate compression ladder|Architecture-aware ladder|Selected direction|
|C12|Candidate MAC accounting|Calculate actual MAC costs for every candidate|Selected direction|
|C13|Numerical regularization|Damping and stabilization details for covariance inversion and whitening|Open|

## **III. MAC accounting and computational budget**

| ID  | Decision                 | Current decision / direction                                                                   | Status               |
| --- | ------------------------ | ---------------------------------------------------------------------------------------------- | -------------------- |
| M01 | MAC accounting scope     | Whole-model counted linear-projection MACs (the primary budget)                                | Decided (locked 2026-12-07) |
| M02 | LM head inclusion        | Included; 136,134,656 of 493,961,216 counted MACs per token (27.56%)                            | Decided (locked)     |
| M03 | Embedding lookup         | Excluded (indexed read, not a matrix multiplication)                                            | Decided (locked)     |
| M04 | Other operations         | Excluded: attention score QK^T, attention-weighted values, normalization, softmax, activations, RoPE, residual and elementwise operations | Decided (locked) |
| M05 | MAC measurement workload | Per processed token position (T = 1); a reduction percentage is T-invariant under this convention | Decided (locked)     |
| M06 | Counted-quantity name    | "counted linear-projection MACs per processed token", never the model's complete cost            | Decided (locked)     |
| M07 | MAC reduction targets    | 10%, 20%, 30% of whole-model counted MACs (40% conditional)                                     | Proposed             |
| M08 | Target feasibility       | Determine achievable whole-model reductions from the candidate database (required target-block reduction is 13.80 / 27.61 / 41.41 / 55.22%) | Empirical validation |
| M09 | Budget matching          | Compare methods using realized rather than nominal MAC reductions                               | Decided              |

## **IV. Evolutionary search configuration**

| ID  | Decision                    | Current decision / direction                        | Status               |
| --- | --------------------------- | --------------------------------------------------- | -------------------- |
| E01 | Evolutionary strategy       | Elitist (1+λ)                                       | Decided              |
| E02 | Chromosome representation   | One operator and compression level per target block | Decided              |
| E03 | Compression-level mutation  | Support mutation of candidate compression levels    | Decided              |
| E04 | Operator mutation           | Support independent OBS/SVD operator mutation       | Decided              |
| E05 | Feasibility handling        | Preserve MAC-budget feasibility                     | Decided              |
| E06 | Number of generations       | Determine experimentally                            | Empirical validation |
| E07 | Population / offspring size | Determine experimentally                            | Empirical validation |
| E08 | Search convergence          | Establish a suitable stopping criterion             | Open                 |
| E09 | Random seeds                | At least three independent seeds where applicable   | Proposed             |

## **V. Calibration, search, and evaluation data**

| ID  | Decision                       | Current decision / direction                                     | Status               |
| --- | ------------------------------ | ---------------------------------------------------------------- | -------------------- |
| D01 | Covariance calibration data    | Separate dataset for activation statistics                       | Decided              |
| D02 | Covariance sample size         | Determine using covariance stability and candidate consistency   | Empirical validation |
| D03 | Calibration representativeness | Use representative language-model inputs                         | Decided              |
| D04 | Search-fitness dataset         | Separate dataset for evolutionary KL evaluation                  | Decided              |
| D05 | Search-fitness dataset size    | Determine using KL stability and candidate-ranking consistency   | Empirical validation |
| D06 | Final test dataset             | Held-out WikiText-2 test windows                                 | Decided              |
| D07 | Final test context length      | Initially investigate 2,048 tokens                               | Proposed             |
| D08 | Data separation                | Calibration, search-fitness, and final test data remain separate | Decided              |
| D09 | Test KL and perplexity         | Evaluate using identical held-out windows and context length     | Decided              |

## **VI. Evaluation methodology**

|ID|Decision|Current decision / direction|Status|
|---|---|---|---|
|V01|Primary quality metric|Held-out KL divergence|Decided|
|V02|Secondary quality metric|WikiText-2 perplexity|Decided|
|V03|Search fitness|Dense-versus-compressed model KL|Decided|
|V04|Zero-shot evaluation|Supporting evaluation, not search fitness|Decided|
|V05|Benchmark subset|ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande|Proposed|
|V06|Benchmark approval|Confirm final benchmark subset with adviser|Adviser approval|
|V07|Parameter reduction|Measure effective retained parameters|Decided|
|V08|Checkpoint size|Measure serialized model storage|Decided|
|V09|Runtime evaluation|Prefill latency and decode performance|Selected direction|
|V10|Runtime measurements|Latency, throughput, peak VRAM, and peak RAM|Decided|
|V11|Runtime workload|Fix hardware, data type, batch size, input length, generation length, and warm-up|Decided|

## **VII. Ablations and comparative experiments**

|ID|Ablation|Purpose|Status|
|---|---|---|---|
|A01|OBS compensation vs. uncompensated removal|Investigate the contribution of OBS compensation|Optional supporting experiment|
|A02|Independent operator mutation|Investigate the contribution of operator-switch flexibility|High priority|
|A03|Fixed vs. searchable operator assignment|Investigate the contribution of evolutionary operator selection|High priority|
|A04|Global KL vs. local reconstruction error|Diagnostic comparison of global and local objectives|Optional diagnostic|
|A05|Evolutionary search configurations|Investigate sensitivity to population, offspring, and generations|Optional sensitivity analysis|
|A06|Shared 5% vs. architecture-aware ladder|Compare compression allocation granularity|Not required; architecture-aware selected|
|A07|Additional ablations|Include only when justified by findings and feasibility|Open|

One final distinction: **the contract's existing priority labels are recommendations for experimental importance, not proof that**

## **VIII. Model scope and generalization**

|ID|Decision|Current decision / direction|Status|
|---|---|---|---|
|S01|Primary model|Qwen2.5-0.5B|Decided|
|S02|Larger-model evaluation|Qwen2.5-1.5B scaling extension|Adviser approval|
|S03|Cross-architecture evaluation|SmolLM-1.7B generalization extension|Adviser approval|
|S04|Model adapters|Architecture-specific adapters with shared compression/search interfaces|Decided|
|S05|Universal architecture support|Not required|Decided|

## **IX. Implementation and feasibility**

|ID|Decision|Current decision / direction|Status|
|---|---|---|---|
|I01|Hardware constraint|RTX 4060 8GB VRAM and 32GB RAM|Decided|
|I02|Memory management|CPU offloading, chunked evaluation, lazy loading, and caching where practical|Decided|
|I03|Software framework|PyTorch and Transformers|Decided|
|I04|Candidate database|Offline generation and storage|Decided|
|I05|Implementation separation|Model adapter, calibration, operators, database, search, reconstruction, evaluation|Decided|
|I06|Reproducibility|Record model, datasets, configurations, seeds, MACs, chromosomes, versions, and resource usage|Decided|
|I07|Peak resource profiling|Profile database generation, covariance collection, search, and inference separately|Decided|

## **X. Decision matrix summary**

This is the high-level view of where the thesis stands.

|Category|Decision state|Remaining work|
|---|---|---|
|Research formulation|Mostly decided|None major|
|Compression methodology|Mostly decided|Numerical stabilization details|
|MAC accounting|Partially decided|Exact counting formula and workload|
|Candidate ladder|Direction selected|Define architecture-aware levels|
|Evolutionary search|Core strategy decided|Hyperparameter experiments|
|Calibration and data|Protocol decided|Sample sizes and context length|
|Evaluation|Mostly decided|Benchmark approval and final configurations|
|Ablations|Core ablations decided|Final prioritization|
|Model scope|Primary model decided|Adviser approval for extensions|
|Implementation|Mostly decided|Validate feasibility and profiling|
## **Observations**

There are three particularly important distinctions:

1. **Methodological commitments are largely established.** We already know what operators, curvature approximation, search objective, and evolutionary strategy we intend to use.
2. **Experimental parameters remain open.** Sample sizes, generations, population, and context length require practical validation.
3. **Scope extensions require approval.** Larger models and additional architecture evaluation should not become implicit requirements.

## **Implementation status after alignment-v2 (2026-12-09)**

This section records implementation evidence only; it does not approve an open decision.

|ID|Alignment-v2 status|Evidence / what changes if the decision changes|
|---|---|---|
|C11/C12|Implemented|Block-level architecture-aware ladder and actual-MAC metadata (`database.info`, accounting tests). Any ladder change rebuilds the database.|
|D1|Selected direction implemented; approval gate|One-query-head rungs with an explicit original query-to-KV map; dense/uneven/KV-cache equivalence passes on the installed HF Qwen2 path. A strict stock-forward reading still needs adviser approval. Rebuild if the rung granularity changes.|
|D3/D4|Provisional values implemented|Probe ladder: MLP 480-channel steps + 3648 cap, attention 1-head steps, SVD ranks solved to the prune MACs, minima 1216 channels / 2 heads. Storage 3.95 GB. Changing rungs/minima rebuilds the database; the built envelope is 0.5433 whole-model.|
|D8|0.5 pp band implemented|Integer band enforced in every mutation; 10k-mutation fuzz test. A wider delta changes `search_hash`, not the database.|
|D9|`uniform_operator_rule` is configurable|Truthful 20-generation probe at 20%: proxy prior starts all-SVD at KL 2.865 and reaches 1.327; fixed-rule prior starts at 0.567 and reaches 0.493. Default remains `proxy`; the option is search-time and hash-visible.|
|D2/D5/D7|Not frozen|Targets 10/20/30 (40 conditional), 512-token test context, and 16/200 are configured but the pre-study and 3-seed grid have not been run. The 10-generation profile predicts ~0.82 h/run at 16/200.|

Uniform/fixed-rule static arms use a minimal single-block rung repair to enter the 0.5 pp band because
one rung on every block of a type moves the whole model by 0.42 pp (MLP) or 0.56 pp (attention).
`search.allocation_repair=false` makes the pipeline fail loudly instead. This interpretation needs a
sentence in Chapter 3 and adviser sign-off.
