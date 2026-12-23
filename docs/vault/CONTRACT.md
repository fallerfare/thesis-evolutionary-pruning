# Thesis Contract: Methodological Scope


## I. Research Problem

The thesis is **not** simply:

> "We combine OBS pruning and SVD using an evolutionary algorithm."

That describes the implementation, not the research problem. The intended research problem is closer to:

> Given a fixed computational budget, can evolutionary selection between second-order structured pruning and whitened low-rank factorization across transformer blocks produce better compression-quality trade-offs than fixed operator choices and single-operator optimization?

### Core Problem Breakdown

| **Element**           | **Meaning** |
| ---                   | --- |
| **Problem**           | Compressing a small language model under a constrained MAC budget |
| **Operators**         | OBS structured pruning and whitened SVD |
| **Decision**          | Which operator and compression level to assign to each block |
| **Optimization**      | Evolutionary search |
| **Constraint**        | Matched total MAC budget |
| **Primary objective** | Minimize model-level KL divergence |
| **Evaluation**        | Held-out KL divergence and WikiText-2 perplexity |

> **Key Distinction:** The research question is not whether SVD is better than OBS. It is whether allowing the search algorithm to choose between the two operators produces a better allocation than restricting or fixing operator choices. Let that distinction guide the rest of your decisions.

### Research Motivation

Transformer language models contain different computational components, particularly attention and MLP blocks, that may respond differently to compression.

A predetermined compression strategy assigns operators according to a fixed rule. For example, a strategy might use low-rank factorization for attention and structured pruning for MLP layers.

However, such a rule assumes that the same operator assignment is appropriate across all blocks.

This thesis investigates whether operator identity should instead become an explicit search variable.

By making both OBS structured pruning and whitened SVD available within a shared candidate space, the proposed methodology investigates whether evolutionary search can discover more effective block-level compression allocations under equivalent computational constraints.

The intended contribution is therefore the investigation of **adaptive operator allocation**, rather than merely combining two compression techniques.


## II. Research Questions

_One primary question and two supporting questions._

### RQ1 — Main Research Question

> Does evolutionary selection between OBS structured pruning and whitened SVD across transformer blocks achieve better compression-quality trade-offs than single-operator and fixed-rule approaches under matched MAC budgets?

This is the central question of the thesis.

It requires comparing:

- Hybrid evolutionary search
- Pruning-only search
- SVD-only search
- Fixed `attention-SVD` / `MLP-OBS` rule

The comparisons must use equivalent realized MAC reductions.

### RQ2 — Operator Allocation

> How does evolutionary search distribute OBS and whitened SVD across attention and MLP blocks, and does the resulting allocation differ from predetermined operator-selection rules?

You don't just want to report that hybrid search performs better. You also want to understand what it discovers.

Questions to investigate:

- Does it consistently favor SVD in attention?
- Does it favor OBS in MLP?
- Are there specific blocks where the opposite happens?
- Does the allocation shift at different compression budgets?
- Are certain blocks consistently more sensitive to one compression operator?

This makes the thesis more compelling than simply combining two compression techniques.

### RQ3 — Search Effectiveness

> Does evolutionary operator selection provide an advantage over simpler allocation strategies, particularly uniform allocation and random search, under the same MAC constraint?

This tests whether the evolutionary component actually contributes to the gains.

Otherwise, if hybrid search performs better, you won't know whether that improvement comes from:

1. Having two available operators.
2. Having different compression levels per block.
3. The evolutionary search itself.


## III. Experimental Design

### A. Main Comparative Experiments (Essential)

All comparisons must use identical MAC targets and evaluation protocols.

The adopted target set is:

$$R \in \{10\%, 20\%, 30\%\}$$

where $R$ represents the realized reduction in total model MACs.

A 40% whole-model target was considered and **dropped on 2026-12-13** (decision C69). Reaching it at
0.5B consumes roughly 86% of the MLP ladder depth and pins every attention block at its floor, which
leaves the search almost no allocation freedom; the 30% MLP-retention floor that defines the ladder
(C62) is incompatible with the eighth step an 8-step ladder would need. The feasibility arithmetic is
recorded in `docs/audit/methodology/methodology_audit_2026-12-10.md` §F.2 and the decision register
(`docs/vault/decisions/decision_matrix/06_CANDIDATE_LADDER.md`, C69).

| **Experiment**         | **Description**                                  | **Answers** |
| ---                    | ---                                              | --- |
| **Dense baseline**     | Original uncompressed model                      | Reference |
| **OBS-only search**    | Evolutionary search restricted to OBS            | RQ1 |
| **SVD-only search**    | Evolutionary search restricted to SVD            | RQ1 |
| **Fixed hybrid rule**  | `Attention-SVD`, `MLP-OBS` assignment with searched levels (`fixed_operator`) | RQ1 |
| **Uniform allocation** | Identical compression level across all blocks    | RQ3 |
| **Random search**      | Random feasible allocations under MAC constraint | RQ3 |
| **EvoHybrid**          | Full operator-selection evolutionary search      | RQ1, RQ2, RQ3 |

#### Comparison Requirements

The following conditions must be controlled:

- Same dense reference model.
- Same target total MAC reductions.
- Same calibration protocol.
- Same search-fitness data where applicable.
- Same held-out test data.
- Same evaluation context length.
- Same compression representation and accounting rules.
- Same evaluation procedure across methods.

**Important:** A nominal compression level is not sufficient to establish a fair comparison. The realized total model MAC reduction must be measured and reported.

If a method cannot achieve an exact target, report its actual reduction and use an appropriately matched comparison rather than presenting different budgets as equivalent.

### B. Ablation Studies (Important)

Ablations isolate which components of the methodology actually drive the result.

| **Ablation**                                                     | **What It Investigates**                                          | **Priority** |
| ---------------------------------------------------------------- | ----------------------------------------------------------------- | ------------ |
| **Hybrid search with vs. without independent operator mutation** | Contribution of operator-switch flexibility                       | **High**     |
| **Fixed operator assignment vs. searchable assignment**          | Contribution of operator selection                                | **High**     |
| **Evolutionary search configurations**                           | Sensitivity to population, offspring ($\lambda$), and generations | **Medium**   |
| **OBS with compensation vs. uncompensated removal**              | Contribution of OBS weight compensation                           | **Low**      |
| **Global KL vs. local reconstruction error**                     | Difference between global and local objectives                    | **Low**      |
| **Shared 5% ladder vs. architecture-aware ladder**               | Effect of compression allocation granularity                      | **Low**      |

#### Ablation Priorities

The first two ablations are directly tied to the central methodology.

The medium-priority items are useful explorations, but should not automatically become mandatory experiments before their computational cost is understood.

The local reconstruction error versus global KL comparison is primarily diagnostic. It can help explain whether locally estimated compression quality corresponds to model-level behavior, but it is not a separate primary research objective. It is measured on the first windows of the covariance split and is therefore in-sample with respect to the covariance that built the candidate; it must be reported as a diagnostic, never as validation or as a search criterion.

Data separation is three-way: covariance calibration, search fitness, and held-out test. There is no separate diagnostic split, and no fourth role may be introduced without a re-proposal.

### C. Allocation Analysis (Strong Supporting Analysis)

Include explicit chromosome inspection in the experimental analysis.

For each MAC target, record:

- Percentage of attention blocks assigned OBS versus SVD.
- Percentage of MLP blocks assigned OBS versus SVD.
- Compression level per block.
- Realized MAC reduction per block.
- Distribution of operator assignments across evolutionary generations, where useful.
- Differences between the resulting allocation and the fixed hybrid rule.

The analysis should investigate whether the evolutionary algorithm discovers consistent structural patterns.

For example:

- Attention blocks may favor SVD.
- MLP blocks may favor OBS.
- Some blocks may prefer the opposite assignment.
- The preferred operator may change as the compression budget becomes more aggressive.

Even if hybrid search does not consistently outperform every baseline, discovering meaningful allocation patterns is a valuable empirical finding.

### D. Evaluation Methodology

The evaluation must distinguish between four dimensions:

1. Language-model quality.
2. Downstream task performance.
3. Compression effectiveness.
4. Runtime and resource efficiency.

These dimensions are related, but they are not interchangeable.

The central thesis contribution remains compression-quality optimization under matched MAC budgets. The additional measurements substantiate the effectiveness and practical implications of the resulting compressed models.

#### D.1 Language-Model Quality

**Primary evaluation dimension**

The core language-model quality metrics are:

- Search KL divergence.
- Held-out test KL divergence.
- WikiText-2 perplexity.

The evolutionary algorithm minimizes:

$$D_{\mathrm{KL}}\left(P_{\mathrm{dense}} \parallel P_{\mathrm{compressed}}\right)$$

However, reporting only the KL measured during evolutionary search would mean reporting how well the algorithm optimized its own objective.

An independent evaluation is therefore necessary.

| **Metric**     | **Dataset**                      | **Purpose**                            | **Role** |
| ---            | ---                              | ---                                    | --- |
| **Search KL**  | Search-fitness set               | Guides evolutionary selection          | Optimization objective |
| **Test KL**    | Held-out WikiText-2 test windows | Measures distribution preservation     | Primary final metric |
| **Perplexity** | Held-out WikiText-2 test windows | Measures next-token prediction quality | Primary final metric |

Use the same held-out test windows and context length for test KL and perplexity.

**Test protocol (approved 2026-12-13; V13, D07).** The whole WikiText-2 test stream is segmented into
146 non-overlapping 2,048-token windows (298,862 tokens). KL to the dense teacher and perplexity are
computed on the same tokens at that context, and the context is stated in every table. The former
40-window × 512-token prefix (6.8 % of the stream) is retired: it understates perplexity by 4–8 % for
every configuration, understates arm differences by 17–27 %, and its KL bias changes sign with the
allocation, so no correction can be applied to it.

Keep three separate datasets:

1. **Covariance calibration data:** Used to estimate activation statistics for OBS and whitened SVD.
2. **Search-fitness data:** Used to calculate KL divergence during evolutionary optimization.
3. **Final test data:** Used for independent evaluation of the selected compressed models.

These datasets must remain separated to avoid evaluation leakage.

##### Why Both KL and Perplexity?

They answer different questions.

- **KL divergence:** How much has the compressed model's output distribution changed relative to the dense model?
- **Perplexity:** How well does the compressed model predict the actual test text?

A compressed model might preserve the dense model's output distribution relatively well while still having poor predictive performance, or vice versa.

Using both metrics provides a more complete evaluation of compression quality.

No additional language-model quality metrics should be introduced merely to make the evaluation appear more comprehensive.

#### D.2 Downstream Task Performance

**Supporting evaluation dimension**

WikiText-2 evaluates language modeling, but it does not directly establish whether downstream capabilities are preserved.

Zero-shot evaluation can provide additional evidence without fine-tuning or updating model parameters.

The proposed evaluation procedure is:

1. Load the original dense model.
2. Evaluate it using a fixed zero-shot benchmark protocol.
3. Apply compression.
4. Evaluate the compressed model using exactly the same protocol.
5. Compare their performance.

Proposed benchmarks:

| **Benchmark**       | **Capability Being Evaluated** |
| ---                 | --- |
| **ARC-Easy**        | Science question answering |
| **ARC-Challenge**   | More difficult science reasoning |
| **PIQA**            | Physical commonsense reasoning |
| **HellaSwag**       | Commonsense and situation completion |
| **WinoGrande**      | Commonsense reasoning and pronoun resolution |
| **MMLU (optional)** | Broad academic and subject knowledge |

These benchmarks help answer:

> Does preserving next-token prediction quality also preserve the model's ability to perform downstream tasks?

A model could retain relatively good perplexity while losing some of its reasoning or knowledge capabilities.

##### Evaluation Decisions

- Retain KL and WikiText-2 perplexity as the primary quality metrics.
- Retain zero-shot benchmarks as supporting evaluation.
- Do not make zero-shot performance the evolutionary fitness objective.
- Use identical evaluation protocols for dense and compressed models.
- Verify that the selected model is suitable for the intended zero-shot evaluation protocol.

The exact benchmark subset remains subject to feasibility and adviser approval. Any reduction of the benchmark requirements in the existing binding contract must be explicitly approved rather than silently removed.

**Approved 2026-12-13 (V05, V06).** ARC-Easy, ARC-Challenge, PIQA, HellaSwag and WinoGrande (MMLU
optional), run through `lm-evaluation-harness` under one prompt template for dense and compressed models.
Execution is deferred to after the methodology freeze so it cannot delay the grid; the harness is not yet
a project dependency, so the approval authorises work, not a result.

**Updated 2026-12-23 (D21.1).** The grid in Chapter 3 runs the two-task subset **ARC-Easy and PIQA**
(61 models × 2 = 122 model–task evaluations, §3.5.4). ARC-Challenge, HellaSwag and WinoGrande remain
deferred; the five-task approval is unchanged as a scope decision.

#### D.3 Compression Effectiveness

**Primary evaluation dimension**

Since the thesis investigates compression under a constrained MAC budget, it must quantify the actual compression achieved.

Three measurements are essential.

##### A. MAC Reduction

MAC reduction is the primary compression constraint.

$$R_{\mathrm{MAC}} = \frac{MAC_{\mathrm{dense}} - MAC_{\mathrm{compressed}}}{MAC_{\mathrm{dense}}} \times 100$$

Report:

- Target MAC reduction.
- Actual realized MAC reduction.
- MAC reduction of the searched modules.
- Whole-model MAC reduction.
- Whether the LM head is included in the accounting (locked: it is; `lm_head` is 27.56% of the
  counted whole-model total, and the target blocks are 72.44%).

The distinction between targeted and realized reduction is important because the contract constrains actual total model MACs, not nominal compression levels.

##### B. Parameter Reduction

Measure how many parameters are retained after compression.

$$R_{\mathrm{params}} = \frac{P_{\mathrm{dense}} - P_{\mathrm{compressed}}}{P_{\mathrm{dense}}} \times 100$$

For hybrid compression, count the effective parameters of the resulting representation.

- **OBS:** Count the retained compact weight matrices.
- **SVD:** Count both factor matrices, $A$ and $B$.
- **Dense:** Count the original weight matrix.

A pruned matrix containing zeros is not necessarily a smaller model. If the original dense tensor dimensions are retained, the representation may not have reduced the actual parameter count or storage footprint.

##### C. Model Storage Size

Measure the actual serialized model size.

| **Measurement**            | **Description** |
| ---                        | --- |
| Original checkpoint size   | Storage occupied by the dense model |
| Compressed checkpoint size | Storage occupied by compressed representations |
| Compression ratio          | Original size divided by compressed size |
| Storage reduction          | Percentage of bytes saved |

These measurements are particularly relevant to the motivation of making small language models more practical in resource-constrained environments.

Remember:

- Parameter count measures the number of stored numerical parameters.
- Checkpoint size measures the actual storage footprint.
- MACs measure computational work.

They are not interchangeable.

#### D.4 Runtime and Resource Efficiency

**Supporting evaluation dimension**

Reducing MACs does not automatically guarantee faster inference.

For example, low-rank factorization reduces the number of multiplications, but its two consecutive matrix operations can introduce overhead.

Similarly, pruning may not produce faster inference if the implementation still executes the original dense tensor dimensions.

Therefore, actual runtime and resource measurements should be included.

| **Metric**            | **What It Measures**             | **Why It Matters** |
| ---                   | ---                              | --- |
| **Inference latency** | Time required to generate tokens | Actual runtime improvement |
| **Throughput**        | Tokens generated per second      | Practical inference performance |
| **Peak VRAM**         | Maximum GPU memory consumed      | GPU deployment feasibility |
| **Peak RAM**          | Maximum system memory consumed   | CPU/offloading feasibility |
| **Checkpoint size**   | Disk storage occupied            | Deployment and distribution |

##### Inference Timing

For autoregressive language models, separate:

1. **Prefill latency:** Time needed to process the input prompt.
2. **Decode performance:** Time needed to generate subsequent tokens.

Additionally, report tokens per second during decoding.

Keep the following fixed across dense and compressed models:

- Hardware.
- Data type.
- Batch size.
- Input sequence length.
- Generation length.
- Inference implementation.
- Warm-up procedure.

Otherwise, comparisons may become misleading.

##### Representation and Runtime Considerations

| **Compression Representation** | **Potential Benefit**             | **Potential Limitation** |
| ---                            | ---                               | --- |
| **Compact OBS pruning**        | Fewer stored and executed weights | Requires structurally reduced dimensions |
| **Factorized SVD**             | Fewer parameters and MACs         | Two matrix multiplications may introduce overhead |
| **Zero-filled dense pruning**  | Reduced nonzero weights           | May not reduce storage or inference time |

This is particularly important for the `HybridLinear` implementation.

If factorized linear operations are used, measure their actual runtime rather than assuming that MAC reduction translates directly into speedup.

##### Measurement Priorities

| **Measurement**      | **Priority** |
| ---                  | --- |
| Actual MAC reduction | Essential |
| Parameter reduction  | Essential |
| Checkpoint size      | Essential |
| Peak VRAM            | High |
| Inference latency    | High |
| Throughput           | Medium |
| Peak system RAM      | Medium |

Given the 8 GB GPU constraint, peak VRAM should be recorded during both database construction and final inference.

Search-time resource consumption and deployment-time resource consumption are different measurements.

#### D.5 Consolidated Evaluation Table

| **Category**            | **Metric**           | **Dataset / Measurement**                   | **Priority** |
| ---                     | ---                  | ---                                         | --- |
| Search objective        | KL divergence        | Search-fitness set                          | Essential |
| Model quality           | Test KL divergence   | Held-out WikiText-2 windows                 | Essential |
| Model quality           | Perplexity           | WikiText-2 test                             | Essential |
| Downstream capabilities | ARC-E, ARC-C         | Zero-shot                                   | Supporting |
| Downstream capabilities | PIQA                 | Zero-shot                                   | Supporting |
| Downstream capabilities | HellaSwag            | Zero-shot                                   | Supporting |
| Downstream capabilities | WinoGrande           | Zero-shot                                   | Supporting |
| Compression             | Actual MAC reduction | Model architecture and candidate allocation | Essential |
| Compression             | Parameter reduction  | Compressed representation                   | Essential |
| Compression             | Checkpoint size      | Serialized model files                      | Essential |
| Runtime                 | Inference latency    | Controlled inference benchmark              | High |
| Runtime                 | Throughput           | Tokens/second                               | Medium |
| Resources               | Peak VRAM            | GPU monitoring                              | High |
| Resources               | Peak RAM             | System monitoring                           | Medium |

All final metrics must be reported consistently across the relevant baselines.

Where applicable, conduct at least three independent runs using different random seeds and report the mean and spread.

### E. Model Scope

This section defines which models will be used to develop, validate, and evaluate EvoHybrid-SLM.

An important distinction must be made between:

- **Scaling evaluation:** Does the methodology continue to work when the model gets larger?
- **Architecture generalization:** Does the methodology work beyond the Qwen2 architecture?

These are different research questions and should not be treated as interchangeable.

#### E.1 Candidate Models

| **Model**        | **Parameters** | **Architecture** | **Intended Role** |
| ---              | ---            | ---              | --- |
| **Qwen2.5-0.5B** | 0.5B           | Qwen2            | Primary model |
| **Qwen2.5-1.5B** | 1.5B           | Qwen2            | Scaling evaluation |
| **SmolLM-1.7B**  | 1.7B           | Llama-style      | Architecture generalization |

**Important scope distinction:** Qwen2.5-0.5B is the binding primary model. The two larger models are proposed extensions, not automatic requirements.

**Implementation status (2026-12-10):** the pipeline is geometry-parameterised. `contract.KNOWN_DIMS` registers both Qwen2.5 geometries, `model.dims` is part of the build hash, and every counted-MAC conversion, ladder step and SVD rank is derived from the geometry of the model being compressed, so there is no model default anywhere in the accounting path. Ladders exist for both models (`configs/qwen05_probe.json`, `configs/qwen15_probe.json` plus smoke variants), and the 1.5B database build has been exercised end to end. SmolLM-1.7B has no adapter yet: it remains a design target, not a runnable model. Whether 1.5B enters the thesis matrix is still the scope decision below.

#### E.2 Why These Models?

##### 1. Qwen2.5-0.5B — Primary Experimental Model

This remains the reference model for the thesis.

Reasons:

- It is the model specified in the original thesis contract.
- It provides a relatively manageable computational workload.
- It serves as the primary environment for developing and validating the methodology.
- It allows the complete experimental matrix to be conducted before expanding the evaluation.

All required baselines, essential ablations, and search configurations should first be validated here.

##### 2. Qwen2.5-1.5B — Scaling Evaluation

The 1.5B model investigates whether the methodology remains practical as model size increases.

Potential measurements include:

- Database construction time.
- Covariance collection time.
- OBS and SVD candidate-generation time.
- Peak memory consumption.
- Evolutionary search runtime.
- Final compression quality.

The complete experimental matrix should not automatically be required for the 1.5B model.

A reduced evaluation could include:

- Dense baseline.
- Fixed hybrid rule.
- OBS-only search.
- SVD-only search.
- EvoHybrid.

This would help establish whether the primary findings from the 0.5B model persist at a larger scale.

##### 3. HuggingFaceTB/SmolLM-1.7B — Architecture Generalization

This model investigates something different: whether the methodology can be adapted beyond Qwen2.

If the implementation only works with Qwen2, the pipeline may be architecture-specific rather than genuinely reusable.

SmolLM-1.7B would help establish whether the methodology can be adapted to another transformer architecture.

However, this requires verifying:

- Attention module structure.
- Q/K/V projection organization.
- Attention head dimensions.
- Grouped-query attention configuration, if applicable.
- MLP structure and activation function.
- Weight dimensions and biases.
- RoPE implementation.
- Model-specific forward behavior.

The model adapter must correctly identify the target blocks and preserve their original forward behavior.

Do not assume that every model with a similar architecture has identical module names or tensor layouts.

#### E.3 Model Adapter Requirements

Model adapters should be included as an implementation extensibility requirement.

Rather than hardcoding Qwen-specific module paths throughout the database and search implementations, introduce an abstraction that describes the model architecture.

Conceptually:

```python
class ModelAdapter:
    def discover_blocks(self, model):
        ...

    def get_attention_components(self, block):
        ...

    def get_mlp_components(self, block):
        ...

    def get_structural_groups(self, block):
        ...

    def validate_compressed_block(self, block):
        ...
```

The adapter should expose a consistent representation to the compression pipeline.

Conceptually:

```text
                 Model
                   |
                   v
               ModelAdapter
                   |
           +-------+-------+
           |               |
           v               v
     Attention Block    MLP Block
           |               |
           v               v
        OBS / SVD        OBS / SVD
           |               |
           +-------+-------+
                   |
                   v
                Database
                   |
                   v
             Evolutionary
                 Search
```

This separates model-specific discovery from model-independent compression and search logic.

**Important:** Model adapters are an implementation extensibility requirement. Supporting every possible transformer architecture is not a thesis requirement.

#### E.4 Proposed Model Evaluation Scope

| **Experiment**               | **Qwen2.5-0.5B** | **Qwen2.5-1.5B**     | **SmolLM-1.7B** |
| ---                          | ---              | ---                  | --- |
| Pipeline compatibility       | Required         | Required if included | Required if included |
| Database generation          | Required         | Required if included | Required if included |
| OBS and SVD validation       | Required         | Required if included | Required if included |
| Main comparative experiments | Full             | Reduced              | Reduced |
| Essential ablations          | Full             | Selected             | Optional |
| WikiText-2 evaluation        | Full             | Full if included     | Full if included |
| Zero-shot evaluation         | Full             | Selected             | Selected if included |
| Resource measurements        | Full             | Full if included     | Full if included |

For larger models, prioritize the main comparisons and resource measurements over repeating every single ablation.

#### E.5 Proposed Model-Scope Decision

| **Scope**                         | **Proposed Decision** |
| ---                               | --- |
| Primary methodology development   | Qwen2.5-0.5B |
| Primary thesis evaluation         | Qwen2.5-0.5B |
| Larger-model scalability          | Qwen2.5-1.5B |
| Cross-architecture generalization | SmolLM-1.7B |
| Additional architectures          | Out of scope |

Adding Qwen2.5-1.5B and SmolLM-1.7B as formal thesis experiments constitutes a scope expansion. Obtain adviser approval before treating them as mandatory.

**Decided 2026-12-13 (S02).** Qwen2.5-1.5B stays **out of the thesis matrix**: registered, buildable and
geometry-complete, but no matrix runs. Any scaling claim is limited to one budget and one seed, and must
state that the same whole-model percentage is a different block-level cut (20 % ⇒ 27.61 % of blocks at
0.5B, 23.56 % at 1.5B). SmolLM-1.7B stays out of scope.


## IV. Methodological Constraints

This section defines the methodological decisions that must remain consistent throughout implementation and experimentation.

These constraints protect the research question from gradually changing as implementation details evolve.

### A. Compression Operators

The candidate database must contain two available compression operators.

| **Operator**               | **Method**                              | **Core Principle** |
| ---                        | ---                                     | --- |
| **OBS structured pruning** | Second-order structured pruning         | Uses inverse-covariance-based structural saliency and closed-form weight compensation |
| **Whitened SVD**           | Truncation-aware low-rank factorization | Uses activation whitening and truncated SVD to obtain low-rank representations |

#### OBS

The OBS implementation must:

- Estimate the relevant input-activation covariance.
- Compute inverse-covariance-based structural saliency.
- Support closed-form weight compensation.
- Support an uncompensated removal variant for ablation.

#### Whitened SVD

The SVD implementation must:

- Collect input-activation statistics.
- Perform Cholesky-based activation whitening.
- Apply truncated SVD in the whitened representation.
- Produce a factorized representation.
- Account for the actual computational cost of the resulting factors.

The two operators must be available within a shared candidate space so that the evolutionary algorithm can select between them.

### B. Curvature and Approximation Scope

The primary methodology uses input-activation covariance for both operators.

The output-space curvature approximation is:

$$G = I$$

This means the methodology uses activation-based curvature information without introducing a separate gradient-derived output curvature model.

The primary scope does not include:

- KFAC-based curvature estimation.
- Gradient-based curvature estimation.
- More elaborate output-space curvature approximations.

These can be discussed as potential extensions or future work.

### C. Candidate Database

The candidate database must be generated offline before evolutionary search.

It must contain candidate compression configurations for the target attention and MLP blocks.

Each candidate should record:

- Target block or module.
- Compression operator.
- Compression level.
- Resulting representation.
- Actual MAC cost.
- Local reconstruction error.
- Required metadata for reconstruction and evaluation.

The database must support both OBS and whitened SVD candidates for the same target modules wherever the operators are structurally applicable.

The purpose is to allow evolutionary search to select among already generated candidates rather than performing expensive compression calculations during every evolutionary operation.

### D. MAC Budget and Compression Ladder

All methods must operate under a shared total MAC constraint.

**The accounting convention is locked (2026-12-07).** "MAC" in this thesis means
**counted linear-projection MACs per processed token** — a defined accounting metric, not a
complete inference-cost measurement, and never to be described as one. The count includes the
query, key, value, and output projections, the gate, up, and down projections, and the `lm_head`
output projection. It excludes the embedding lookup, the attention score product `QK^T`, the
attention-weighted value product, normalization, activation functions, softmax, rotary position
embedding, residual additions, masking, and other elementwise operations. Because every included
operation scales with the number of processed token positions, a reduction percentage is
independent of sequence length and phase, so the budget is stated per token. For Qwen2.5-0.5B the
counted total is 493,961,216 per token, of which the target attention and MLP blocks are
357,826,560 (72.44%) and `lm_head` is 136,134,656 (27.56%).

The candidate database must provide a common basis for comparing compression configurations.

Two ladder strategies were considered:

1. **Shared percentage ladder:** A common set of compression percentages, such as 5% increments.
2. **Architecture-aware ladder:** Candidate levels determined by the structural characteristics and feasible dimensions of each module.

**Resolved (F6, 2026-12-13):** an architecture-aware ladder whose *rule* is a shared percentage,
realised on each geometry's 32-divisible width. MLP step `Δ = round32(0.10·I)` = 480 (0.5B) / 896
(1.5B), seven steps, deepest rung = the largest multiple of Δ that keeps ≥ 30% of `intermediate`
(3360 / 6272). Attention removes one query head per rung down to `min_kept_heads = kv_heads` (2 at
both models). No remainder rung: every step is Δ, so a budget-neutral level swap stays neutral.
`min_kept_channels` is derived as `I − deepest rung` (1504 / 2688), never declared independently.
The 30% retention floor is a constraint on the search space, not a measured quality threshold.
Both invariants are enforced by configuration validation (`src/evohybrid/config.py`).

The selected ladder allows fair comparisons between OBS and SVD because both operators are placed on
the same rung indices with actual MAC costs recorded for every candidate.

Regardless of the selected ladder, the total MAC budget must be based on actual model-level computational cost rather than nominal compression percentages.

### E. Evolutionary Search

The evolutionary algorithm uses an elitist $(1+\lambda)$ strategy.

Each chromosome represents a complete compression allocation across the target blocks.

For each block, the chromosome specifies:

- Operator identity: OBS or SVD.
- Compression level: Selected candidate from the database.

The search must support independent operator selection across blocks.

The fitness objective is model-level KL divergence:

$$\min_{\mathbf{x}} D_{\mathrm{KL}}\left(P_{\mathrm{dense}} \parallel P_{\mathrm{compressed}(\mathbf{x})}\right)$$

subject to:

$$\mathrm{MAC}(\mathbf{x}) \leq \mathrm{MAC}_{\mathrm{budget}}$$

The search must:

- Use an elitist $(1+\lambda)$ evolutionary strategy.
- Support mutation of compression levels, within one block type (budget-neutral by construction) and across
  the two block types (one rung up in one, one rung down in the other, with the band repair absorbing the
  remainder).
- Support independent operator mutation.
- Preserve feasibility with respect to the MAC budget.
- Evaluate candidate allocations using the search-fitness dataset.

**Initial parent (approved 2026-12-13; E10).** The search starts from a uniformly random feasible
allocation, drawn three times and keeping the lowest-fitness draw (`init: random`, `init_restarts: 3`).
The proxy-steered start is withdrawn: on one build and one target (20 %, build `9a4d0c9e`) it began
at KL 2.865 against 0.567 for a fixed-rule start; a separate 10 % run on build `5f62dc21` began at
0.626 for a random ×3 start. These three numbers are **not** one comparison: only 2.865 vs 0.567 is
same-build/same-target, and 0.626 is a different budget and database. The initialisation effect is
therefore evidenced at 20 %; a matched 10 % comparison is not quoted until it is measured.

The split of counted MACs between attention and MLP is a **searched quantity**, not a constant: the
cross-type move changes it, and every run reports it (`per_type`, `init_per_type`,
`attention_share_shift`).

**No backpropagation or fine-tuning is performed inside the evolutionary search loop.**

The algorithm selects among precomputed compression candidates rather than updating model parameters through gradient-based training.

### F. Evaluation Separation

The following stages must remain distinct:

| **Stage**              | **Purpose** |
| ---                    | --- |
| Covariance calibration | Estimate activation statistics |
| Candidate generation   | Construct OBS and SVD candidates |
| Evolutionary search    | Select block-level compression configurations |
| Final evaluation       | Measure held-out model quality and compression effectiveness |

Search-fitness data must not be reused as final test data.

The final evaluation must independently assess the selected compressed models.


## V. Out-of-Scope Explorations

The following areas may be interesting, but they are not part of the primary thesis methodology unless explicitly approved as scope changes.

| **Exploration**                              | **Reason for Exclusion** |
| ---                                          | --- |
| Gradient-based fine-tuning after compression | Changes the optimization procedure and introduces an additional training stage |
| Backpropagation within evolutionary search   | Outside the derivative-free candidate-selection methodology |
| KFAC and gradient-derived curvature          | Extends the primary activation-based curvature approximation |
| Alternative compression operators            | The primary comparison is restricted to OBS and whitened SVD |
| Quantization                                 | Introduces another compression dimension |
| Knowledge distillation                       | Adds a separate training objective |
| Neural architecture search                   | The architecture is not being optimized |
| Inference-engine or kernel optimization      | The thesis evaluates compression, not the development of a specialized runtime |
| Universal transformer architecture support   | Model adapters are an extensibility requirement, not a universal compatibility claim |
| Additional model families                    | Requires an approved expansion of the model scope |

### Distinguishing Supporting Evaluation from New Research Objectives

Some activities are allowed as supporting measurements without becoming new research objectives.

For example:

- Measuring inference latency does not turn the thesis into an inference-engine optimization project.
- Measuring zero-shot benchmarks does not turn the thesis into a reasoning-model improvement project.
- Measuring checkpoint size does not turn the thesis into a storage-format optimization project.
- Investigating local reconstruction error does not replace global KL as the search objective.

The central research question must remain unchanged.


## VI. Feasibility and Implementation Requirements

### A. Hardware Constraints

The current development environment is:

| **Resource** | **Available** |
| ---          | --- |
| GPU          | NVIDIA RTX 4060 |
| VRAM         | 8 GB |
| System RAM   | 32 GB |

The primary implementation must remain feasible under this hardware configuration.

The 8 GB peak VRAM limit specified in the original contract remains a feasibility constraint unless the adviser approves a change.

### B. Memory Management

The implementation should:

- Support CPU offloading where practical.
- Use chunked logit evaluation.
- Avoid unnecessarily retaining multiple full model copies on the GPU.
- Cache dense teacher outputs where possible.
- Support lazy loading of database payloads.
- Record peak VRAM and system RAM.

Database construction, covariance collection, search, and final inference must be considered separately when measuring resource consumption.

A model that fits during final inference may still exceed the available memory during database generation.

### C. Implementation Dependencies

The planned environment includes:

| **Dependency**         | **Purpose** |
| ---                    | --- |
| PyTorch (>= 2.1)       | Tensor operations and model implementation |
| Transformers (>= 4.45) | Pretrained model loading and architecture integration |
| Safetensors (>= 0.4)   | Model and tensor storage |
| NumPy (>= 1.24)        | Numerical operations |
| Packaging              | Version and dependency handling |
| Datasets               | WikiText-2 calibration and evaluation data |

CUDA should be used where available and practical.

Exact versions should be recorded for reproducibility.

### D. Implementation Architecture

The implementation should maintain separation between the following components:

1. **Model adapter:** Identifies attention and MLP structures.
2. **Calibration module:** Collects input-activation statistics.
3. **OBS implementation:** Generates structured pruning candidates.
4. **Whitened SVD implementation:** Generates low-rank factorization candidates.
5. **Database builder:** Stores candidate representations, MAC costs, and (separately, as an in-sample diagnostic) local reconstruction errors.
6. **Evolutionary search:** Selects candidate configurations under a shared MAC constraint.
7. **Model reconstruction:** Builds the compressed model from selected candidates.
8. **Evaluation module:** Measures quality, compression, and resource efficiency.

The implementation should allow compression operators and model adapters to remain separate from evolutionary search logic.

This makes it possible to evaluate the same search procedure across different candidate operators or supported architectures without rewriting the optimization algorithm.

### E. Reproducibility Requirements

Record the following for each experiment:

- Model identifier and revision.
- Dataset and split configuration.
- Calibration sample count.
- Search-fitness sample count.
- Final evaluation configuration.
- Random seed.
- MAC target and realized MAC reduction.
- Evolutionary population and offspring configuration.
- Number of generations.
- Selected chromosome.
- Operator allocation per block.
- Candidate database version.
- Software and hardware configuration.
- Runtime and peak memory measurements.

Where applicable, report results across at least three independent random seeds.

## **VII. Unresolved Decisions and TODOs**

The following decisions should be finalized before the experimental methodology is considered frozen.

> **Maintained register:** `docs/vault/decisions/decision_matrix/` (revision 3, 2026-12-12) is the single
> source of truth for every decision below and for the implementation-level decisions this table does not
> list. Where the two disagree, the register records the disagreement explicitly; this table is the approval
> surface, not the evidence base.

| **Decision**                       | **Current Position**                                  | **Proposed Direction**                                                                                            | **Updated Status**          |
| ---------------------------------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------- |
| Final MAC reduction targets        | Decided: 10%, 20%, 30% of whole-model counted MACs; 40% dropped (C69) | Keep 10%, 20%, 30%; feasibility verified with whole-model MAC accounting (envelopes 50.57% / 59.56%) | Decided (2026-12-13)        |
| MAC accounting convention          | Locked: counted linear-projection MACs per token; `lm_head` included, attention score/value products and embedding lookup excluded | Whole-model counted MACs, 493,961,216 per token for Qwen2.5-0.5B; target blocks 72.44% of the total                          | Locked (2026-12-07)         |
| Candidate compression ladder       | Decided: architecture-aware, rule-derived (F6)         | Architecture-aware ladder with actual MAC costs recorded for every candidate; 10% step, seven steps, 30% retention floor, `min_kept_heads = kv_heads` | Decided (2026-12-13)        |
| Number of evolutionary generations | To be determined experimentally                       | Determine through preliminary search experiments and convergence analysis                                         | Unresolved                  |
| Population and offspring size      | To be determined experimentally                       | Determine through preliminary search experiments and computational feasibility                                    | Unresolved                  |
| Search-fitness dataset size | Decided: staged 8,192 → 32,768 → 65,536 tokens, 16 → 4 → 1 survivors, disjoint finalist block (D05, E14) | Flat 8,192 is the screening stage only: 6.1 measured 30.5 % of final-stage decisions differing and +0.0137 held-out KL for staging, at 3.77× wall clock | Decided (2026-12-13) |
| Covariance calibration sample size | Decided: 256 × 512 = 131,072 tokens (D02) | 6.2: the 128→256 doubling halves the residual drift on 11 of 12 spaces at +4.5 s of collection; the 1 % Frobenius rule is withdrawn (D11) and the criterion is per-space error stability with the `L23.o_proj` exception named (D12) | Decided (2026-12-13) |
| Final test context length | Decided: 2,048 tokens (V13, D07). **Confirmatory stream moved to the WikiText-2 validation split on 2026-12-23 (D1.2 = B): 128 windows × 2,048 tokens, 193 unused, 262,016 scored positions, dense PPL 13.637; the old test stream (146 windows, 298,862 positions) is exploratory** | The 40 × 512 prefix was 6.8 % of the stream and understated PPL by 4–8 %; KL and PPL are computed on the same scored positions | Decided (2026-12-13); stream changed 2026-12-23 |
| Zero-shot benchmark subset | Approved: ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional); the paper grid runs ARC-Easy + PIQA (D21.1) | Five tasks approved; two-task grid subset recorded 2026-12-23, three tasks deferred; one prompt template for dense and compressed; execution deferred to after the freeze | Approved (2026-12-13); two-task subset recorded 2026-12-23 |
| Number of random seeds             | At least three where applicable                       | Retain at least three independent seeds where computationally feasible                                            | Proposed                    |
| Qwen2.5-1.5B inclusion | Decided: out of the thesis matrix (S02) | Registered, buildable and geometry-complete; a scaling claim only at one budget and one seed, stating that 20 % of the whole model is 27.61 % of blocks at 0.5B and 23.56 % at 1.5B | Decided (2026-12-13) |
| SmolLM-1.7B inclusion              | Architecture generalization extension                 | Consider reduced evaluation to investigate cross-architecture applicability                                       | Adviser approval            |
| Runtime evaluation protocol        | Prefill and decode measurements                       | Measure prefill latency, decode latency, and tokens per second under controlled conditions                        | Proposed (Adviser approval) |
| Additional ablations               | Based on feasibility and experimental findings        | Prioritize essential methodological ablations; select supplementary ablations based on feasibility                | Unresolved                  |

**Distinction in the statuses:**

- **Conceptually resolved:** We have established the methodological direction, although implementation details may remain.
- **Direction selected:** We have chosen an approach, but its precise implementation still needs definition.
- **Proposed:** We have a reasonable initial configuration that still needs validation.
- **Unresolved:** We still need to investigate and decide.
- **Adviser approval:** Requires confirmation before becoming a formal thesis commitment.

### Scope-Freezing Principle

Once the adviser approves the methodological scope, changes to the following should be treated as methodological changes rather than ordinary implementation adjustments:

- Research questions.
- Compression operators.
- Curvature approximation.
- Search objective.
- Evolutionary search strategy.
- MAC constraint and accounting.
- Evaluation datasets and metrics.
- Primary model.

Changes should be documented, justified, and proposed for approval before implementation.

Implementation details can be refined as needed as long as they preserve the approved methodology.


## VIII. Final Scope Summary

### A. What This Thesis Investigates

EvoHybrid-SLM investigates whether evolutionary selection between OBS structured pruning and whitened SVD across transformer attention and MLP blocks can produce better compression-quality trade-offs under matched total MAC budgets.

It evaluates whether this hybrid selection strategy offers advantages over:

- OBS-only evolutionary search.
- SVD-only evolutionary search.
- A predetermined attention-SVD / MLP-OBS rule.
- Uniform compression allocation.
- Random feasible allocation.

It also examines the resulting operator allocations and the contribution of operator-selection flexibility.

### B. Primary Contributions

The intended contributions are:

1. **A shared candidate space for OBS and whitened SVD:** An offline database that makes both compression operators available for block-level selection.
2. **Evolutionary operator allocation:** A search procedure that jointly selects operator identity and compression level across transformer blocks under a MAC constraint.
3. **Matched-budget empirical comparison:** An evaluation of hybrid search against single-operator and fixed-rule alternatives.
4. **Block-level allocation analysis:** An investigation of the compression patterns discovered by evolutionary search.

These are intended methodological and empirical contributions. Their effectiveness must be established by the experiments rather than assumed in advance.

### C. Final Evaluation Hierarchy

| **Evaluation Dimension**               | **Metrics**                                                | **Role** |
| ---                                    | ---                                                        | --- |
| **Compression-quality trade-off**      | Search KL, test KL, WikiText-2 perplexity                  | Primary |
| **Compression effectiveness**          | Actual MAC reduction, parameter reduction, checkpoint size | Primary |
| **Downstream capability preservation** | Zero-shot benchmarks                                       | Supporting |
| **Practical resource efficiency**      | Inference latency, throughput, peak VRAM and RAM           | Supporting |

### D. Final Model Hierarchy

| **Role**                          | **Model** |
| ---                               | --- |
| Primary methodology development   | Qwen2.5-0.5B |
| Primary thesis evaluation         | Qwen2.5-0.5B |
| Larger-model scalability          | Qwen2.5-1.5B, subject to approval |
| Cross-architecture generalization | SmolLM-1.7B, subject to approval |

### E. Guiding Principle

The central contribution of this thesis is not the combination of two compression techniques, nor the development of a universally applicable compression framework.

It is the investigation of **evolutionary operator selection under matched computational constraints**.

Every experiment, ablation, metric, and implementation decision should either:

1. Help answer whether adaptive operator selection produces better compression-quality trade-offs;
2. Explain how and why the search allocates compression operators across transformer blocks; or
3. Establish the practical compression and resource implications of the resulting models.

If an experiment does not meaningfully contribute to one of these purposes, it should be considered supplementary or outside the primary scope.

**The methodology should be broad enough to answer the research questions convincingly, but narrow enough to remain experimentally feasible and methodologically defensible.**
