# EvoHybrid-SLM: MAC Accounting Convention and Architecture-Aware Compression Ladder

> **Purpose:** This document explains how computational cost should be counted in EvoHybrid-SLM, how that accounting interacts with the candidate compression ladder, and which decisions must be specified before the experimental methodology is frozen.
>
> - **Primary model:** Qwen2.5-0.5B
> - **Compression operators:** OBS structured pruning and activation-whitened truncated SVD
> - **Search:** Elitist evolutionary selection of an operator and compression candidate for each target block
> - **Primary constraint:** Matched reduction in total model MACs

---

## 1. Why this decision matters

The thesis investigates whether evolutionary selection between OBS structured pruning and whitened SVD can find better block-level compression allocations than single-operator or fixed-rule alternatives **under matched computational budgets**.

That comparison is only meaningful if every method is evaluated using the same definition of computational cost.

A nominal label such as "30% compression" is not enough. It could mean:

- 30% fewer MACs in the modules being compressed;
- 30% fewer MACs across the entire model;
- 30% fewer parameters; or
- 30% lower checkpoint size.

These quantities are different and must not be used interchangeably.

The contract already requires actual candidate MAC costs and states that the total MAC budget must be based on actual model-level computational cost rather than nominal compression percentages. The precise accounting convention, including LM-head treatment, remains to be finalized.

## 2. What is a MAC?

A multiply–accumulate (MAC) is one multiplication followed by an accumulation. For a matrix multiplication

$$Y_{B\times M} = X_{B\times K}W_{K\times N},$$

the conventional MAC count is

$$\operatorname{MAC}(XW) = BMKN.$$

Here, $BM$ is the number of input rows (for example, batch size times token positions), $K$ is the input width, and $N$ is the output width.

A MAC is often reported as two floating-point operations (FLOPs): one multiplication and one addition. This document uses **MACs**, not FLOPs, as the budget unit. The implementation must not mix the two conventions.

For a linear layer with input width $d_{\text{in}}$, output width $d_{\text{out}}$, and $T$ processed token positions:

$$\operatorname{MAC}_{\text{linear}} = T\,d_{\text{in}}d_{\text{out}}.$$

Bias additions, normalization, activation functions, softmax, elementwise operations, and data movement are not MACs under this matrix-multiplication count. They may affect latency, but should not be silently added to the MAC total.

## 3. Whole-model MACs versus target-module MACs

### 3.1 Target-module MACs

The target modules in this thesis are transformer attention and MLP components. A target-only reduction measures the savings within those components:

$$R_{\text{target}} = \frac{M_{\text{target,dense}} - M_{\text{target,compressed}}}{M_{\text{target,dense}}}.$$

This is useful for analyzing how effectively the compression operators reduce the work in the modules they modify. However, it does not describe the reduction in total model computation.

### 3.2 Whole-model MACs

A whole-model reduction includes both the compressed components and all other operations included in the chosen model-forward accounting convention:

$$R_{\text{whole}} = \frac{M_{\text{whole,dense}} - M_{\text{whole,compressed}}}{M_{\text{whole,dense}}}.$$

A useful decomposition is:

$$M_{\text{whole}} = \sum_{i=1}^{N} M_i + M_{\text{fixed}},$$

where:

- $M_i$ is the MAC cost of the selected candidate for target block/module $i$;
- $M_{\text{fixed}}$ is the cost of model components that are not changed by the compression search, but are included in the accounting scope.

**Proposed direction:** Define the primary budget as a reduction in **whole-model MACs**. Also report target-module MAC reduction as a diagnostic, so readers can see how much of the targeted computation was removed.

This is the more direct interpretation of a fixed computational budget for the model, and it avoids describing a target-module reduction as though it were the same reduction achieved by the entire model.

### 3.3 Illustrative example (hypothetical numbers)

Suppose a model has the following dense MAC costs for one specified workload:

| Component                                                    | Dense MACs      |
| ------------------------------------------------------------ | --------------- |
| Target attention and MLP modules                             | 90 billion      |
| Other included fixed components, including output projection | 10 billion      |
| **Whole model**                                              | **100 billion** |

If compression reduces target-module MACs by 30%, it saves 27 billion MACs:

$$90 \times 0.30 = 27 \text{ billion MACs}.$$

The compressed whole-model cost is then 73 billion MACs, so:

$$R_{\text{whole}} = \frac{100 - 73}{100} = 27\%.$$

Thus, **30% target-module reduction is only 27% whole-model reduction** in this example. The numbers are illustrative, not measured values for Qwen2.5-0.5B.

## 4. What belongs in the whole-model count?

The convention must state which forward-pass operations are counted. At minimum, the accounting specification should consider the following.

| Component | Proposed treatment | Explanation |
| --- | --- | --- |
| Attention Q/K/V/O projections | Include | Matrix multiplications; some projections may be structurally changed by compression |
| Attention score calculation ($QK^\top$) | Include | Its cost depends on sequence length and attention dimensions |
| Attention-weighted value calculation | Include | Its cost depends on sequence length and attention dimensions |
| MLP projections | Include | Matrix multiplications; these are target modules |
| LM head / output projection | Include in whole-model count | Producing vocabulary logits requires computation even if its weights are tied to the input embeddings |
| Input embedding lookup | Exclude from MAC count | It is an indexed lookup, not a dense matrix multiplication |
| Normalization, activation, softmax, residual additions, elementwise operations | Exclude from the primary MAC total; document this convention | They consume runtime but are not counted as multiply–accumulate matrix operations here |
| RoPE and masking operations | Exclude from the primary MAC total; document this convention | These are not dense matrix multiplications under this convention |
| Other fixed model components | Include if they perform counted matrix multiplications in the defined forward workload | They belong in the denominator even if they are not compressed |

### 4.1 LM head and tied embeddings

The LM head deserves explicit treatment.

Some language models share (tie) the input embedding matrix and output projection weights. Weight sharing reduces duplicated parameter storage, but it does **not** remove the computation required to project hidden states into vocabulary logits.

Therefore, the proposed convention is:

- Exclude the input embedding lookup from MACs.
- Include the output projection when logits are computed.
- Count the output projection once per token position for which logits are actually produced.
- Do not count the shared embedding weights twice as parameters or storage merely because they are used in two roles.

The actual number of output positions depends on the workload. A full-sequence evaluation may compute logits at many positions, while generation prefill may compute only the final prompt position's logits in an optimized inference path. The MAC workload must specify which behavior is being counted.

### 4.2 Fixed components and the denominator

Any included component that the search does not compress remains in the whole-model denominator and in the compressed model's total MAC count.

This matters because fixed computation limits the maximum possible whole-model reduction. If a large share of the original model's MACs is outside the searchable attention and MLP modules, the target modules must deliver a larger local reduction to achieve a given whole-model target.

Before adopting target reductions such as 20%, 30%, and 40%, calculate the achievable range using the actual Qwen2.5-0.5B architecture and candidate database.

## 5. MAC cost depends on the inference workload

A model does not have one workload-independent MAC count. The count depends on such conditions as:

- batch size;
- prompt or sequence length;
- whether the workload is prefill or decode;
- how many token positions produce logits;
- attention implementation and whether causal masking avoids computing masked positions.

For example, linear projections scale approximately linearly with the number of processed token positions. Full self-attention score and value operations have a sequence-length-dependent cost that grows approximately quadratically with sequence length during full-sequence prefill.

Consequently, the contract should define a **reference MAC workload** for the primary budget comparison. All methods must use that same workload and counting implementation.

### 5.1 Prefill and decode

Autoregressive inference has two distinct phases:

- **Prefill:** process the prompt, typically with many token positions in parallel.
- **Decode:** process newly generated tokens incrementally while attending to the available context (often using a KV cache).

Their operation counts differ. A MAC budget based on prefill should not be presented as though it were a complete decode-workload count.

**Proposed direction:** Choose one clearly specified reference workload for the primary whole-model MAC constraint. Report prefill and decode runtime separately under controlled conditions in the runtime evaluation. If the thesis later chooses to report both prefill and decode MACs, define each separately rather than combining them into one ambiguous number.

The final reference sequence length and exact logits policy remain open decisions. They should be coordinated with the evaluation context-length decision.

## 6. How OBS and whitened SVD change MAC costs

The search must use the cost of the **resulting executable representation**, not a nominal compression percentage.

### 6.1 OBS structured pruning

For structured pruning, the retained dimensions determine the resulting matrix shape.

For a retained linear weight matrix

$$W' \in \mathbb{R}^{d_{\text{in}}' \times d_{\text{out}}'},$$

the linear-layer MAC cost for $T$ token positions is

$$M_{\text{OBS}} = T\,d_{\text{in}}'d_{\text{out}}'.$$

This formula assumes the pruning implementation produces genuinely smaller structural dimensions and the forward pass executes those smaller matrices.

A dense-shaped matrix with zeros in removed positions does not automatically reduce dense MACs. If the original dimensions are still executed, the dense matrix multiplication cost remains. The implementation must therefore distinguish structural pruning from zeroing weights.

The exact structural groups and dimension changes must preserve the model's tensor compatibility (for example, attention-head and projection relationships).

### 6.2 Whitened SVD

For a matrix

$$W \in \mathbb{R}^{m\times n},$$

a rank-$r$ factorization represents it using two factors, for example:

$$W \approx AB, \qquad A \in \mathbb{R}^{m\times r}, \quad B \in \mathbb{R}^{r\times n}.$$

The factorized linear computation is:

$$XW \approx (XA)B.$$

Its MAC cost for $T$ token positions is:

$$M_{\text{SVD}} = T(mr + rn) = Tr(m + n).$$

The original dense matrix cost is:

$$M_{\text{dense}} = Tmn.$$

The factorized form reduces this linear-layer MAC count when:

$$r(m + n) < mn.$$

The rank alone is not enough to determine savings: the matrix dimensions matter. The factors must actually be executed as two smaller matrix multiplications. The factor ordering may be reversed depending on the implementation, but the cost is the same.

For the thesis's whitened SVD procedure, whitening determines the approximation; the MAC count of the deployed factorized linear operation is calculated from its final factor dimensions. Whitening and SVD candidate-generation work is offline preprocessing and should not be added to the model's per-inference MAC count. Its time and memory belong in database-construction/resource reporting.

### 6.3 Candidate cost record

Each candidate should store enough metadata to reproduce its MAC calculation. At minimum:

- target block/module identifier;
- operator identity (OBS or whitened SVD);
- compression level / retained dimensions or rank;
- original and resulting matrix dimensions;
- resulting representation type and factor shapes;
- per-module MAC cost under the reference workload;
- whether the candidate is structurally executable as represented;
- any fixed operations affected by the structural change;
- local reconstruction error and other existing candidate metadata.

The database should store actual calculated MAC costs, not just a label such as "rank 50%" or "prune 20%".

## 7. Architecture-aware compression ladder

### 7.1 What the ladder represents

The candidate compression ladder defines the set of precomputed compression choices available for each target module.

For each module, the database provides feasible OBS and whitened SVD candidates at different compression strengths. The evolutionary algorithm selects one candidate for each target block/module.

The ladder is therefore the **search space**. MAC accounting is the **cost model** used to compare combinations of choices and enforce the total budget.

They are related, but they are not the same decision:

| Decision                     | Question                                                                           |
| ---------------------------- | ---------------------------------------------------------------------------------- |
| Candidate compression ladder | Which compression configurations are available for each module?                    |
| MAC accounting convention    | How much computation does each configuration cost under the defined workload?      |
| Whole-model MAC budget       | Which combinations of candidates satisfy the target total computational reduction? |

### 7.2 Shared percentage ladder versus architecture-aware ladder

**Shared percentage ladder:** Every module is offered the same nominal percentage steps (for example, 5%, 10%, 15%, and so on).

Potential advantages:

- simple to describe;
- superficially uniform across modules;
- straightforward to implement as a first baseline.

Limitations:

- equal nominal percentages do not imply equal MAC savings;
- feasible structural dimensions differ between modules;
- OBS and SVD have different cost relationships;
- small modules may not support every percentage step;
- a fixed percentage grid may omit useful feasible ranks or structural group sizes.

**Architecture-aware ladder:** Candidate levels are generated from the feasible dimensions and structure of each module and operator.

Potential advantages:

- respects each module's actual dimensions and structural constraints;
- can include valid OBS structural removals and SVD ranks;
- avoids assuming that identical nominal percentages imply equivalent costs;
- allows the database to record each candidate's actual MAC cost.

Potential limitations:

- requires more careful candidate-generation logic;
- the number and spacing of candidates may differ across modules;
- candidate density and computational cost need to be controlled;
- fairness must be established through actual MAC matching, not by pretending that each module has identical ladder steps.

### 7.3 Proposed direction: architecture-aware ladder

The user has selected the **architecture-aware ladder** as the intended direction.

The rationale is consistent with the thesis: the search should choose among feasible operator-specific compression candidates, and the computational constraint should be based on actual costs.

This choice does **not** remove the need for a shared whole-model MAC budget. "Architecture-aware" describes how candidates are generated; "matched MAC" describes how complete allocations are compared.

The ladder should be designed so that:

1. Each target module has feasible OBS and whitened SVD candidates wherever both operators are structurally applicable.
2. Candidate levels reflect valid dimensions/ranks for that particular module.
3. Each candidate's actual MAC cost is calculated under the same reference workload.
4. Candidates are not assigned a universal MAC saving merely because they occupy the same ordinal position or nominal percentage.
5. The evolutionary algorithm can combine candidates across modules while checking the whole-model constraint.

The architecture-aware ladder should not become an unconstrained or incomparable search space. Comparability comes from the common cost model and matched whole-model budgets, not from identical per-module percentage labels.

### 7.4 Does architecture-aware mean every module gets completely different levels?

Not necessarily. It means candidate levels are derived from what is structurally valid and useful for that module.

Some modules may happen to share candidate dimensions or similar reduction levels. Others may have different feasible choices. The method should record the actual dimensions and costs rather than force every module onto an identical percentage grid.

The number of candidate levels per module is still a design decision. Too few levels make the search coarse; too many increase database size and can enlarge the combinatorial search space. This should be determined with feasibility and search-resolution experiments, not assumed in advance.

## 8. How the evolutionary search uses MAC costs

A chromosome represents one complete allocation across the target blocks. For each block, it specifies:

- operator identity: OBS or whitened SVD;
- selected compression candidate/level from that block's database.

If $c_i$ is the selected candidate for target module $i$, then:

$$M_{\text{compressed}}(\mathbf{c}) = M_{\text{fixed}} + \sum_{i=1}^{N} M_i(c_i).$$

For a target whole-model reduction $R_{\text{target}}$, the corresponding maximum permitted MAC cost is:

$$M_{\text{budget}} = (1 - R_{\text{target}})M_{\text{dense}}.$$

The feasibility condition is:

$$M_{\text{compressed}}(\mathbf{c}) \leq M_{\text{budget}}.$$

The evolutionary objective remains the contract's model-level KL divergence objective:

$$\min_{\mathbf{c}} D_{\mathrm{KL}}\left(P_{\mathrm{dense}} \parallel P_{\mathrm{compressed}(\mathbf{c})}\right)$$

subject to the whole-model MAC constraint.

**Important:** The MAC accounting convention does not change the fitness objective. KL remains the search objective; MAC is the computational constraint.

### 8.1 Exact targets and feasible candidates

A discrete candidate database may not contain an allocation whose realized MAC count equals the target exactly.

The methodology must therefore define how it handles this:

- Is the constraint an upper bound, allowing a solution to use fewer MACs than the budget?
- Is there a permitted matching tolerance for comparisons?
- How are results compared if one baseline cannot reach the exact target?
- Is a candidate allocation that is substantially more compressed than the target considered comparable, or should a closer allocation be selected?

**Proposed direction:** Treat the target as a maximum permitted MAC budget (a feasibility ceiling), while reporting the realized whole-model MAC reduction for every result. For cross-method quality comparisons, use a predeclared MAC-matching tolerance or compare quality-versus-realized-MAC curves/nearest feasible points. Do not claim two results are matched-budget if their realized costs materially differ.

The tolerance value and matching procedure are not yet finalized.

### 8.2 Baseline fairness

The same whole-model MAC accounting function and workload must be used for:

- dense baseline;
- OBS-only search;
- SVD-only search;
- fixed attention-SVD / MLP-OBS rule;
- uniform allocation;
- random feasible allocation;
- full EvoHybrid search.

A baseline must not be credited with a target reduction based only on its nominal compression setting. Record its realized whole-model MAC count and reduction.

For uniform allocation, "uniform" should describe the allocation rule, not override actual cost accounting. Applying the same nominal percentage to every module does not guarantee a particular whole-model reduction.

## 9. Proposed accounting procedure

A reproducible implementation can follow this sequence:

1. **Define the reference workload.** Fix batch size, sequence/prompt length, prefill/decode phase, and logits positions counted.
2. **Count the dense model.** Calculate the MACs of all included operations using actual Qwen2.5-0.5B module dimensions and the same counting rules.
3. **Separate target and fixed costs.** Identify searchable attention/MLP components and included uncompressed components.
4. **Generate architecture-aware candidates.** Generate valid OBS structural configurations and whitened SVD ranks for each applicable target module.
5. **Calculate each candidate's cost.** Use the actual resulting matrix/factor dimensions and the reference workload.
6. **Validate executable shapes.** Confirm that the stored representation corresponds to the operations the compressed model will actually execute.
7. **Build complete allocations.** Sum candidate costs plus fixed costs for each chromosome.
8. **Enforce the budget.** Reject, repair, or otherwise handle allocations that exceed the defined budget, according to the finalized search implementation.
9. **Evaluate all methods consistently.** Use the same accounting function and workload for every baseline and search method.
10. **Report realized values.** Report target reduction, realized whole-model reduction, target-module reduction, and any budget mismatch.

A useful sanity check is that selecting the dense/original candidate for every target module should reproduce the dense model's counted MAC total (within any explicitly documented counting convention).

## 10. Decisions to finalize

The table distinguishes requirements already present in the contract from proposed resolutions and decisions that remain open.

| Decision                      | Current position / proposed direction                                                      | Status                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------- |
| Primary accounting scope      | Whole-model MACs for the main budget                                                       | **Proposed; finalize**                            |
| Target-module MACs            | Also report as a diagnostic                                                                | **Proposed**                                      |
| LM head                       | Include output-projection MACs when logits are computed                                    | **Proposed; specify workload**                    |
| Input embedding lookup        | Exclude from MAC count                                                                     | **Proposed**                                      |
| Tied embeddings               | Count output projection computation once where used; do not double-count shared parameters | **Proposed**                                      |
| Fixed uncompressed components | Include their counted MACs in the whole-model total and denominator                        | **Required by whole-model accounting; enumerate** |
| Non-matrix operations         | Exclude from primary MAC total and state exclusions                                        | **Proposed convention**                           |
| MAC vs FLOP convention        | Use MACs consistently; do not mix FLOPs into MAC totals                                    | **Recommended specification**                     |
| Reference workload            | Fix batch, sequence length, prefill/decode phase, and logits policy                        | **TODO**                                          |
| Attention MAC formula         | Define whether causal masking is counted as theoretical useful work or actual kernel work  | **TODO**                                          |
| Candidate ladder              | Architecture-aware levels based on feasible module dimensions/ranks                        | **User-selected direction; formalize**            |
| Candidate granularity         | Decide number/spacing of feasible levels per module/operator                               | **TODO**                                          |
| OBS MAC cost                  | Count the compact structurally pruned dimensions actually executed                         | **Required; implement and validate**              |
| SVD MAC cost                  | Count both factor multiplications using actual factor shapes                               | **Required; implement and validate**              |
| Candidate database fields     | Store dimensions, representation, and actual MAC cost                                      | **Required in substance; schema to finalize**     |
| Budget definition             | Maximum permitted whole-model MAC cost for a target reduction                              | **Proposed**                                      |
| Budget matching               | Define tolerance / nearest-feasible comparison policy                                      | **TODO**                                          |
| Maximum achievable reduction  | Calculate from fixed cost and feasible candidate limits before fixing target percentages   | **TODO**                                          |
| Baseline accounting           | Same MAC function/workload for every baseline                                              | **Required by fair comparison**                   |
| Final reduction targets       | Proposed 20%, 30%, 40% in the contract                                                     | **Still TODO; check feasibility**                 |

## 11. Recommended provisional decisions

For the next contract revision, the following wording is a defensible provisional direction. It should not be treated as adviser-approved or fully frozen until the open workload and matching details are specified.

1. **Use whole-model MAC reduction as the primary computational constraint.**
2. **Include the LM-head output projection** in whole-model MAC accounting whenever its logits computation is part of the defined workload; exclude the input embedding lookup.
3. **Include all other counted fixed components** in the whole-model denominator, even when they are not searchable or compressed.
4. **Use an architecture-aware candidate ladder**, with feasible OBS structures and SVD ranks determined per module.
5. **Calculate actual MACs for every candidate** from the resulting executable dimensions and factor shapes.
6. **Use one shared MAC accounting function and reference workload** across all methods.
7. **Report target-module and whole-model reductions separately.**
8. **Treat target MAC reductions as budget ceilings**, report realized reductions, and establish a matching tolerance before claiming matched-budget comparisons.
9. **Check the maximum achievable whole-model reduction** before finalizing the proposed 20%, 30%, and 40% targets.

## 12. Suggested contract replacement text

The following is a proposed replacement/extension for the existing **IV.D. MAC Budget and Compression Ladder** section. It incorporates the chosen architecture-aware direction while leaving unresolved numerical details explicit.

### D. MAC Budget and Architecture-Aware Candidate Ladder

All methods must be compared under a shared **whole-model MAC budget**. The primary MAC reduction is defined as

$$R_{\mathrm{MAC}} = \frac{\mathrm{MAC}_{\mathrm{dense}} - \mathrm{MAC}_{\mathrm{compressed}}}{\mathrm{MAC}_{\mathrm{dense}}} \times 100.$$

The whole-model count includes the MACs of the compressed attention and MLP modules and all other included model operations under a fixed reference workload. The LM-head output projection is proposed to be included whenever logits are computed by that workload; the input embedding lookup is excluded from the MAC count. The exact operation-inclusion policy, reference sequence length, prefill/decode phase, batch size, and logits policy must be specified before the accounting convention is frozen.

The candidate database will use an **architecture-aware compression ladder**. Candidate levels will be generated from the feasible structural dimensions of each target module and the valid ranks of its OBS and whitened SVD representations. Identical nominal compression percentages will not be assumed to produce identical MAC savings across modules or operators.

Each candidate must record its operator, target module, resulting representation and dimensions, compression level, local reconstruction error, and actual MAC cost under the reference workload. OBS costs must reflect the compact structural dimensions actually executed; SVD costs must include both factorized matrix multiplications. Zeroing entries while retaining the original dense dimensions must not be counted as a structural MAC reduction.

For a complete chromosome, the compressed whole-model MAC count is the sum of the selected candidate costs and the included fixed-component costs. Evolutionary search minimizes model-level KL divergence subject to the whole-model MAC budget. The same accounting function and workload must be used for every baseline and search method.

The proposed 20%, 30%, and 40% targets remain provisional until the maximum achievable whole-model reduction is calculated. Since discrete candidate choices may not produce an exact target, the methodology must define a budget ceiling and a MAC-matching tolerance or nearest-feasible comparison procedure. Every result must report both target and realized whole-model MAC reduction, with target-module reduction reported separately.

---

## References and further reading

The following sources provide background for the operation-counting distinctions discussed here. They are supplementary references; the thesis contract remains the authority for the proposed methodology.

- [Transformer complexity and MAC accounting](https://qualifying-exam.hsulab.net/en/dl-transformer) — decomposes attention projections, attention score/value operations, and feed-forward computation.
- [Counting parameters, FLOPs and memory of a transformer](https://mseyfi.github.io/llm-vlm/transformers/counting-parameters-flops-and-memory-of-a.html) — discusses counting from actual architecture dimensions, including grouped-query attention and MLP structure.
- [The generation loop: prefill and decode](https://mseyfi.github.io/llm-vlm/inference/the-generation-loop-prefill-and-decode.html) — explains why prefill and incremental decoding have different workloads and logits behavior.
- [Compressing Language Models using Low-Rank Decomposition and Characterizing the Accuracy–Efficiency Trade-offs](https://escholarship.org/content/qt0t6967h4/qt0t6967h4.pdf) — discusses computation and efficiency measurement for low-rank language-model compression.
