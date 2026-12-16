# CHAPTER 3: RESEARCH METHODOLOGY

This chapter describes how this study will design, build, and evaluate EvoHybrid-SLM, a training-free framework that chooses, for every attention and MLP block of a small language model, both a compression operator and a compression level under a fixed computational budget. Section 3.1 presents the research design and maps each specific objective to a section. Section 3.2 defines the model and the counted-MAC budget that every condition must respect. Section 3.3 prepares the three mutually disjoint data splits. Section 3.4 builds the offline candidate database in which both operators are offered at matched cost. Section 3.5 specifies the evolutionary search, and Section 3.6 the controlled comparison and the statistical analysis. Section 3.7 closes with ethical considerations and limitations.

## 3.1 Research Design

This study will employ an experimental research design with a developmental component. The developmental component is the construction of EvoHybrid-SLM: a candidate database in which second-order Optimal Brain Surgeon (OBS) structured pruning and Cholesky-whitened singular value decomposition (SVD) are both available for every attention and multilayer-perceptron (MLP) block, at cost-matched compression levels, and an evolutionary search that selects one operator and one level per block. The experimental component is the controlled comparison of the models this pipeline produces against single-operator searches, the fixed attention-SVD/MLP-pruning rule used by hand-designed hybrids (Li et al., 2024; Yao & Gultepe, 2026), shared-level uniform allocations, and random search, all drawn from the same database and held to the same whole-model budget of counted multiply-accumulate operations (MACs).

The design follows from the research question, which is comparative: does moving the operator choice from a fixed rule into the searched decision space lower the divergence from the dense model at an equal counted-MAC cost? That question can only be answered by holding the model, the data, the budget, the candidate pool, and the evaluation protocol constant while varying only the allocation rule. Evolutionary allocation has been evaluated the same way within a single operator family (Sieberling et al., 2024; Tang et al., 2025). What this study adds is the operator identity as a searched variable; it does not propose a new operator, a new search algorithm, or a new theory.

**Approach.** The study is quantitative and uses only secondary sources: a publicly released model checkpoint and a public text corpus. No training or fine-tuning data are collected, no gradient is computed, and no human participants are involved.

**Phases.** The study proceeds in four phases: (1) data preparation and split isolation, (2) candidate database construction, (3) implementation of the evolutionary search engine, and (4) controlled evaluation. Phase 2 depends on Phase 1, because the database is built from the covariance split. The four phases are executed on Qwen2.5-0.5B; Qwen2.5-1.5B repeats them at one budget with one seed as a scale check (Section 3.2.1). Table 3.1 maps each specific objective to the section that carries it out and to its output and check. Sections 3.3 and 3.4 follow the data-to-database build order rather than the objective numbering, so objective 2 is carried by Section 3.3 and objective 1 by Section 3.4; Table 3.1 names the section for each objective.

**Answerable outcome.** The study commits in advance to what counts as an answer (Section 3.6.5). A result in which pruning is preferred in most or all blocks is a valid outcome, and it will be reported as a per-block map of where each operator is selected, not as a failure of the method.

**Table 3.1.** Plan of the Specific Objectives, Activities, Outputs, and Checks

| Specific objective (Section 1.3.2) | Section | Activity: how it will be done | Output | Check: how it will be known that it worked |
|---|---|---|---|---|
| 1. Design and construct an offline candidate database of OBS and whitened-SVD representations on a cost-matched ladder | 3.4 | Collect input covariances per input space; generate both operators at every rung; record executable shapes and actual counted MACs | One versioned database | Dense round trip passes; stored MACs equal MACs recomputed from shapes; operator unit tests pass (Section 3.4.6) |
| 2. Gather, prepare, and isolate the data splits | 3.3 | Tokenize WikiText-2; build disjoint covariance, search-fitness, and test splits from one recorded permutation | Three disjoint, seeded, recorded splits | Disjointness asserted; the covariance split passes the error-stability criterion for 11 of the 12 measured matrix/input-space pairs, with the named exception reported (Section 3.3.3) |
| 3. Design and implement the EvoHybrid-SLM search engine | 3.5 | Implement the elitist (1+λ) search over one (operator, rung) gene per block, three mutations, band repair, and the staged KL fitness | Search engine, configuration, and one record per run | A run is reproducible from its seed; every accepted allocation lies inside the MAC band |
| 4. Evaluate and compare the compressed models against the baselines | 3.6 | Run all conditions at 10%, 20%, and 30% budgets; measure test KL, perplexity, and compression | Result, allocation, and split tables | Realized budgets matched (Section 3.6.3); paired intervals reported (Section 3.6.5) |

## 3.2 Models and the Counted-MAC Budget

### 3.2.1 Models

The primary model is **Qwen2.5-0.5B**, loaded in bfloat16 from a pinned checkpoint revision (Qwen Team, 2024). The scale-check model is **Qwen2.5-1.5B**, which has the same Qwen2 block layout — grouped-query attention (Ainslie et al., 2023), gated MLP, untied output head — but a different width, depth, and head size (Qwen Team, 2024). A second size of the same family is used so that any difference between the two models cannot be attributed to a different block design. The scale check is one budget at one seed rather than a second matrix: at the 20% budget it will run the hybrid, the two single-operator searches, and the fixed rule, and its results will be reported as a direction check. Both models use the same tokenizer, so they will be calibrated, searched, and tested on identical token windows.

The geometry of a model is declared in its configuration and checked against the checkpoint when the model is loaded; a declared geometry that disagrees with the checkpoint is refused rather than silently accepted.

In each transformer layer the study searches two units, called **blocks**: the attention block (the query projection *q* and the output projection *o*; the key and value projections *k* and *v* are counted but never compressed) and the MLP block (the *gate*, *up*, and *down* projections). This gives 48 searchable blocks for the 0.5B model. Block granularity follows the structured-pruning practice of Tang et al. (2025): coarse enough that both operators act on the same structural unit, fine enough to give the search a meaningful allocation problem.

### 3.2.2 Counted MACs

All conditions are compared on one accounting metric: the **counted linear-projection MACs per processed token**. For a linear layer with input width *d*in and output width *d*out, the count per token is given by Equation 3.1; a factorized layer of rank *r* costs *r*(*d*in + *d*out).

$$ M_{\mathrm{lin}} = d_{\mathrm{in}} \cdot d_{\mathrm{out}} \qquad (3.1) $$

The counted operations are the *q*, *k*, *v*, *o*, *gate*, *up*, and *down* projections of every layer and the language-model head. The embedding lookup is excluded because it is an indexed read, not a matrix multiplication. The attention score product and the attention-weighted value product are also excluded because they depend on sequence length, which would make the metric length-dependent; normalization, activations, softmax, rotary position embedding, and residual additions are excluded because neither operator edits them. The count is therefore an accounting metric for the compressed projections, not a measurement of inference cost, and no speed-up will be claimed from it. The convention is defined by this study, which is why it is stated in full. The exclusion is not neutral across block types. Removing one query head also removes that head's share of the attention score and value products, which at a 2,048-token context is 262,144 MACs per token against the 114,688 the budget credits, so the metric credits 30.4% of a pruned head's saving at that context and attention compression is cheaper in counted MACs than in executed MACs. The operator contrast at a fixed rung is unaffected, because both operators act on the same projections; the attention/MLP allocation reported for RQ2 is measured in this currency and is interpreted accordingly.

Because both operators only remove or factorize weight matrices, and because biases and embeddings lie outside both counts, the reduction in counted MACs inside the blocks equals the reduction in their weight parameters exactly. A dense *m* × *n* matrix costs *mn* counted MACs per token and stores *mn* parameters; kept at rank *r*, it costs and stores *r*(*m* + *n*) of each; and structured pruning removes whole weight elements, one counted MAC per token and one parameter at a time, so an output channel of that matrix takes *n* of each with it and an input channel takes *m*. That identity is why the percentages reported here are commensurable with the parameter ratios used in the low-rank literature (Yuan et al., 2023; Wang et al., 2024), and it holds only under the stated exclusions.

**Table 3.2.** Model Geometry and Counted MACs per Token

| Quantity | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| Layers / hidden width / MLP width | 24 / 896 / 4,864 | 28 / 1,536 / 8,960 |
| Query heads / key-value heads / head width | 14 / 2 / 64 | 12 / 2 / 128 |
| Searchable blocks | 48 | 56 |
| Attention block (q, k, v, o) | 1,835,008 | 5,505,024 |
| MLP block (gate, up, down) | 13,074,432 | 41,287,680 |
| All layers | 357,826,560 | 1,310,195,712 |
| Language-model head | 136,134,656 (27.56%) | 233,373,696 (15.12%) |
| Whole model | 493,961,216 | 1,543,569,408 |

### 3.2.3 Budgets

Budgets are stated as reductions of whole-model counted MACs: 10%, 20%, and 30%. These targets were selected to evaluate the proposed method across increasing compression levels, consistent with the ranges examined in prior work on training-free low-rank compression (Yuan et al., 2023; Wang et al., 2024) and evolutionary structured pruning (Tang et al., 2025). The 30% upper bound defines the experimental scope of this study and does not represent a compression limit of the proposed method.

The language-model head is included in the whole-model count but is never compressed, so a whole-model target *R* requires a larger reduction inside the searchable blocks. With *M* the dense whole-model count, *L* the head count, and *B* the dense block total, the target ceiling and the implied block reduction are given by Equation 3.2, and Table 3.3 gives both conversions for each registered geometry.

$$ M_{\max} = \lfloor (1-R)\,M \rfloor, \qquad \rho_{\mathrm{blocks}} = 1 - (M_{\max} - L)/B \qquad (3.2) $$

**Table 3.3.** Whole-Model Targets and the Implied Block-Level Reduction

| Whole-model target | Block reduction, 0.5B | Block reduction, 1.5B |
|---|---|---|
| 10% | 13.80% | 11.78% |
| 20% | 27.61% | 23.56% |
| 30% | 41.41% | 35.34% |

Because the head is a larger share of the 0.5B model, the same whole-model target is a harsher block-level cut on 0.5B than on 1.5B. Every comparison across the two geometries states both numbers, and no result is described as "the same budget" across models without this qualification.

A candidate allocation is **feasible** when its realized whole-model count lies in the band of Equation 3.3 – at most the ceiling and at most  *δ* · *M* below it – with the band width *δ* set to 0.5 percentage points of the dense whole-model count. The upper bound enforces the budget: no allocation may count more MACs than the ceiling, so no condition can win on quality by compressing less than its target. The lower bound caps overcompression at *δ* · *M*, so every arm is evaluated at the counted cost its label claims. The band is a design choice of this study and a feasibility envelope only: Section 3.6.3 governs comparability, which is a separate and tighter requirement. Feasibility is always evaluated on the actual MACs recorded for each stored candidate, never on nominal levels.

$$ M_{\max} - \delta M \;\le\; L + \sum_i M_i(g_i) \;\le\; M_{\max} \qquad (3.3) $$

The width *δ* is fixed by what the chromosome has to be able to express, not by a quality criterion. A repair stops at the first legal single-block move, so it leaves an allocation at most one MLP rung below the ceiling, 0.2612 percentage points on the 0.5B model, and a cross-type mutation – the only mutation that moves counted MACs between attention and MLP, and therefore the only one that can change the attention/MLP split the search reports – shifts the whole-model count by 0.2380 percentage points, one MLP rung less one query head. A band narrower than 0.2612 + 0.2380 = 0.4992 percentage points cannot hold that pair: measured from the repaired uniform start, the cross-type draw survives every attempt at *δ* = 0.49 percentage points and about 46% of them at 0.48 on the 0.5B model at the 20% budget. In the other direction the band must stay below the spacing of the uniform staircase, 0.5572 percentage points, because one shared fraction moves every attention block together, so two different uniform levels would both be admissible in a wider band. The widths that keep the mutation alive and still identify a single uniform level are therefore 0.499 < *δ* < 0.557 percentage points, and *δ* = 0.5 percentage points is used throughout; the same figure is the granularity at which a realized level is reported as off target in this literature (Sieberling et al., 2024, mark sparsity more than 0.5 percentage points below nominal). The price of the width is measured rather than assumed: a 0.5-point slip is worth 0.011, 0.020 and 0.016 nats of KL at the 10%, 20% and 30% budgets (Section 3.6.2), which at 10% exceeds the 0.009-nat resolution of the paired test, so membership in the band is never reported as a budget match and Section 3.6.3 enforces comparability at 0.05 percentage points, one tenth of the band.

## 3.3 Data Preparation and Split Isolation

### 3.3.1 Source and Construction

The corpus is WikiText-2 (Merity et al., 2017), raw version. Calibrating on held-out training text and reporting on the test split is the standard protocol for training-free compression (Frantar & Alistarh, 2023; Wang et al., 2024; van der Ouderaa et al., 2023). The training text is joined, tokenized with the Qwen2.5 tokenizer, and cut into non-overlapping 512-token windows; the window order is permuted once with a recorded seed, and consecutive blocks of that permutation are assigned to the covariance and search-fitness splits, so no window can appear in two splits. The test text is tokenized the same way and read only during the final evaluation. No additional filtering or deduplication is applied, preserving the original corpus content for the experimental procedure. Table 3.4 lists the resulting splits with their sizes and roles.

The experimental corpus is organized into three disjoint data splits: covariance, search fitness, and test. The search-fitness split is further divided into screening, mid-stage, and finalist evaluation stages, as detailed in Table 3.4.

Separating the splits is a design requirement, not a convenience: if the search optimized a model on the same windows used to report its quality, the reported number would measure how well the search fit its own objective. Evolutionary compression methods keep their search data separate from evaluation data for the same reason (Sieberling et al., 2024; Tang et al., 2025), and Tang et al. (2025) report that a search scored on the evaluation metric overfits it.

**Table 3.4.** Data Splits and Their Roles

| Split | Source and windows | Tokens | Role |
|---|---|---|---|
| Covariance | WikiText-2 train, 256 windows × 512, one recorded permutation | 131,072 | Input-activation covariances for both operators |
| Search fitness, screening | The first 32 of the 64 fitness windows, 256-token context | 8,192 | KL fitness for every offspring in every generation |
| Search fitness, mid | The same 64 windows at 512-token context | 32,768 | KL fitness for the four survivors |
| Search fitness, finalist | Disjoint block, 128 windows × 512 | 65,536 | KL fitness for the parent-versus-finalist decision |
| Test | WikiText-2 test, whole stream, 146 windows × 2,048 | 298,862 scored positions | Reported test KL and perplexity only |

### 3.3.2 Test Protocol

The test split is the whole WikiText-2 test stream, segmented into non-overlapping 2,048-token windows with no context carried across windows. Evaluating the entire test set follows Sieberling et al. (2024), and the 2,048-token context follows the evaluation settings of Frantar et al. (2022) and Frantar and Alistarh (2023). Test KL divergence and perplexity are computed on the same scored positions at the same context length, in a single streamed pass, so that a difference between them cannot come from different data.

The context length is stated in every table because it changes absolute perplexity substantially. Published results often use strided windows at the model's maximum context, so comparisons are interpreted with differences in evaluation context and windowing protocol taken into account.

### 3.3.3 Calibration Size and Acceptance Criterion

The calibration split is accepted on an **error-stability** criterion rather than on convergence of the covariance matrix itself: for every measured matrix and input space, the whitened-SVD reconstruction residual at the probe rung (960 MLP channels removed in the MLP; three query heads in attention) must change by less than 3% when the calibration sample is doubled from 128 to 256 windows. A sample of 128–256 calibration sequences (65,536–131,072 tokens at the 512-token window) is the common choice in this literature (Frantar et al., 2022; Frantar & Alistarh, 2023; Wang et al., 2024); the 3% bound is the same sensitivity figure SVD-LLM reports for calibration-data changes (Wang et al., 2024), applied here to the reconstruction residual rather than to final quality; it is placed on the reconstruction error because that error, not the covariance entries, is what the database stores and the operators use.

At 256 windows the criterion holds for 11 of the 12 measured matrix/input-space pairs on Qwen2.5-0.5B (0.19–2.76%); the whitening of the output projection in the final layer is the named exception (L23.o_input drifts by 7.03%), reported rather than averaged away. The three MLP-input spaces — the covariance that whitens the gate and up projections, the largest matrices in the model — carry the same truncated-SVD residual as the other spaces (0.83–2.76%), so the criterion covers every space the database whitens. A universal pass-or-fail threshold cannot be written for the data that exists, so the result is reported as a per-space table with the exception visible. The relative change of the covariance in Frobenius norm is reported as a diagnostic only: no affordable sample meets a 1% threshold on it, so it certifies nothing and is not used as the acceptance rule.

The calibration window is 512 tokens. A matched-token comparison of 512-token and 2,048-token windows, at 65,536 tokens each, showed no stability gain from the longer window, so the shorter one is kept; it is a cost-driven departure from calibrating at the model's maximum context (Frantar et al., 2022; Frantar & Alistarh, 2023).

## 3.4 Candidate Database Construction

**Purpose.** Building a level database offline and searching over it follows Tang et al. (2025) and Sieberling et al. (2024); this study extends it to two operators. The database is what makes the comparison controlled. The search in Section 3.5 never compresses a matrix; it only selects among entries that already exist. Every condition in Section 3.6 therefore draws from the same pool of compressed blocks, and two models produced by different conditions differ only in which entries were chosen. Figure 3.1 shows how the phases connect.

![Figure 3.1](figures/fig3_1.png)

**Figure 3.1.** Architecture of the EvoHybrid-SLM pipeline. The dense checkpoint is read through a model adapter that exposes the attention and MLP blocks; one calibration pass accumulates an input-activation covariance per input space; the two operators turn each covariance and weight matrix into rungs; the database stores those rungs with their executable shapes and realized costs; the search selects one rung per block; the selected blocks are rebuilt inside the real forward pass; and the evaluation harness measures the resulting model on held-out data.

### 3.4.1 Shared Local Objective

Both operators minimize the same layer-wise reconstruction error of a weight matrix W on its calibration inputs X (Equation 3.4), where Ŵ is the compressed matrix. This objective is used by the source methods of both operators (Tang et al., 2025; Wang et al., 2024). Its curvature is the input Gram matrix H = XXT, which is the Hessian of this layer-wise problem (Frantar & Alistarh, 2023), with the output-side curvature taken as the identity. Calling OBS "second-order" in this study therefore means second-order in this layer-wise objective, not in the model loss. The approximation is shared by both operators, so it gives them the same objective rather than one that favours either; the SVD side attains the optimum of that objective at its rank, while the OBS mask is greedy (Section 3.4.3); loss-aware curvature (van der Ouderaa et al., 2023; Li et al., 2026) is outside the scope of the study and is named as future work.

$$ \min_{\hat{W}} \lVert WX - \hat{W}X \rVert_F^2 \qquad (3.4) $$

### 3.4.2 Covariance Collection

One forward pass of the dense model over the covariance split records the inputs of every searched matrix and accumulates the mean input covariance *H* = (1/*N*) Σ *x x*T for each distinct **input space**. Each layer has four: the attention input (read by *q*), the attention output (read by *o*), the MLP input (read by *gate* and *up*), and the intermediate activation (read by *down*). The spaces differ in scale even where they share a width, so each matrix is always paired with the covariance of its own input space. A width check alone cannot detect a mismatched pairing — the attention input and the MLP input are both 896-wide at 0.5B — and the pairing is therefore verified by a dedicated unit test. Each covariance is damped by adding 1% of its mean diagonal to the diagonal, the value used by Frantar and Alistarh (2023), and factorized in float64.

### 3.4.3 Operator A: OBS Structured Pruning

Optimal Brain Surgeon removes weights while correcting the remaining ones with second-order information (Hassibi & Stork, 1993); this study uses its structured, layer-wise form (Tang et al., 2025). Pruning removes whole structural **groups**. In the MLP block a group is 32 intermediate channels (the group size used by Tang et al., 2025): the matching rows of *gate* and *up* and columns of *down*, with MACs credited for all three matrices. In the attention block a group is one whole query head: its rows of *q* and its columns of *o*. Key and value heads are never pruned, because each is shared by several query heads under grouped-query attention (Tang et al., 2025); the retained query heads keep their original key-value assignment. Groups are scored by the group saliency of Equation 3.5, the reconstruction error that remains after removing group *G* and optimally compensating the rest, where *W*:,G are the columns of the output matrix belonging to the group and [*H*−1]GG is the corresponding block of the damped inverse covariance (Tang et al., 2025). A sum of per-channel scores is not used, because it ignores the correlation between channels in a group.

$$ s_G = \operatorname{tr}\!\left( W_{:,G}\,\bigl([H^{-1}]_{GG}\bigr)^{-1} W_{:,G}^{\top} \right) \qquad (3.5) $$

After a group is removed, the remaining columns are corrected in closed form by Equation 3.6, which is the exact least-squares refit of the retained columns. Removal is **greedy**, a sequential schedule chosen by this study (the source method states a joint choice of groups): the lowest-saliency group is removed, *H*−1 is downdated exactly, the remaining groups are re-scored, and the process repeats. One pass to the deepest rung produces every rung as a snapshot, the updated output matrix together with the kept indices. Because the sequence is greedy, the mask at rung *k* is a sequence of locally optimal removals, not the best of all subsets of that size. Biases are kept dense. In the MLP the matching *gate* and *up* rows are removed, and in attention the *q* rows of a removed head, but the removal is exact rather than approximate: dropping those rows leaves the block's output identical to zeroing the corresponding *down* (or *o*) columns, so it introduces no error of its own. The error of a removed group is absorbed by the surviving columns of the output matrix, which Equation 3.6 corrects: this is the group-structured form of OBS.

$$ \Delta W = -\,W_{:,G}\,\bigl([H^{-1}]_{GG}\bigr)^{-1}\,[H^{-1}]_{G,:} \qquad (3.6) $$

### 3.4.4 Operator B: Whitened SVD

For each matrix in scope (*q* and *o* in attention; *gate*, *up*, and *down* in the MLP; *k* and *v* stay dense, mirroring the pruning operator), the damped covariance is factorized as *H* = *SS*T, the whitened matrix *WS* is decomposed as *U*Σ*V*T, and the rank-*r* approximation is stored as two factors (Equation 3.7), following the truncation-aware whitening of Wang et al. (2024). Under whitening, the reconstruction loss of Equation 3.4 equals the energy of the discarded singular values, so truncating the smallest singular values is optimal for that loss. One decomposition is stored per matrix and sliced to the rank each rung needs.

$$ A = U_r \Sigma_r, \qquad B = V_r^{\top} S^{-1}, \qquad \hat{W} = AB \qquad (3.7) $$

The split of Σ between the two stored factors is a storage convention rather than part of the method: the source method stores the balanced form UrΣr1/2 and Σr1/2VrTS-1, and this build stores A = UrΣr and B = VrTS-1, which reconstructs the same matrix at every rank; the split therefore changes conditioning, not the approximation. Both factors are stored in bfloat16 and the factorization is computed in float64.

No sequential parameter update and no low-rank adaptation are applied. This is not a weakened variant: with identity output curvature the whitened basis already diagonalizes the objective, so the training-free singular-value correction of Safari and Hutter (2026) is identically zero here. Each operator is used in its source method's strongest training-free form under this objective: the truncated whitened decomposition is optimal for the shared layer-wise loss, while the OBS mask is greedy (Section 3.4.3), which Section 3.7 records as a limitation.

### 3.4.5 The Cost-Matched Ladder

The ladder is the set of levels (**rungs**) at which each block can be compressed. It is defined by rules applied identically to both registered geometries, so that a rung index means the same relative depth in both, following the equal-step level construction of Tang et al. (2025):

•  **MLP pruning.** The step is Δ = 10% of the intermediate width rounded to a multiple of 32 (480 channels at 0.5B, 896 at 1.5B); a fixed step is published practice (Sieberling et al., 2024), the percentage form is this study's. The deepest rung is the largest multiple of Δ that keeps at least 30% of the width, a rule of this study. This gives seven non-dense rungs, eight levels including the dense block, in both models, and the kept floor is derived from the ladder rather than declared a second time.

•  **Attention pruning.** One query head per rung, the pruning unit of Tang et al. (2025), down to one retained query head per key-value group, giving 12 removable heads at 0.5B and 10 at 1.5B. A percentage step is not used because a head is the operator's natural unit and any plausible percentage rounds to one head in both models.

•  **SVD pairing.** At every pruning rung, the SVD candidate uses one shared rank for the block's matrices, chosen so that its realized counted MACs match those of the pruning candidate at the same rung. The match is exact for attention and within 0.05% of a block for the MLP, where ranks are integers. The cost-matched pairing across two operators is this study's own construction. A rung is offered with both operators only if the two costs differ by less than 0.1% of the block.

The pairing is what makes the operator gene meaningful: switching operator at the same rung leaves the budget essentially unchanged, so the search compares operators at equal cost rather than trading quality for compression. Level 0 is the dense block and is not stored. Table 3.5 gives the resulting ladder for both geometries.

**Table 3.5.** Ladder per Block Type and Model

|  | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| MLP step | 480 channels = 1,290,240 MACs (9.87% of block) | 896 channels = 4,128,768 MACs (10.00% of block) |
| MLP rungs | 7 (deepest keeps 1,504 of 4,864 channels, 30.9%) | 7 (deepest keeps 2,688 of 8,960 channels, 30.0%) |
| Attention step | 1 head = 114,688 MACs (6.25% of block) | 1 head = 393,216 MACs (7.14% of block) |
| Attention rungs | 12 (keeps 2 of 14 query heads) | 10 (keeps 2 of 12 query heads) |
| Operators per non-dense rung | OBS and paired SVD |  |
| Largest reachable whole-model reduction | 50.57% | 59.56% |

The largest reachable reduction exceeds the 30% budget in both geometries, so no budget sits at the edge of the ladder, and each of the three budgets can be reached by concentrating depth on some blocks rather than by placing every block at the deepest rung. The two block types do not have equal allocation freedom, and that bounds how far the split can move: MLP blocks carry 87.7% of the block MACs, so one MLP rung step is 0.2612 points of the whole model while one attention head is 0.0232 points. On the 20% budget the reachable attention share of the target-block MACs was measured at 4.25–17.17% (dense 12.31%) by a 24-generation cross-type probe, so the split is searched but within that range, and every result reports it.

### 3.4.6 Stored Entries and Verification

Each entry stores its block, operator, rung, kept indices or rank, the compressed payload, and the actual counted MACs computed from the executable shapes.

The database is written atomically and carries a version covering the geometry, the ladder, the covariance split, and the operator settings; any change to these produces a new version, and a database whose version does not match the configuration is refused rather than silently reused. Algorithm 1 summarizes the construction.

**Algorithm 1** Candidate Database Construction

**Require:** Dense model *f* with geometry *D*; covariance split *X*cal; ladder rules; damping *λ*d = 0.01

**Ensure:** Database *𝒟* of (block, operator, rung) entries with payloads and actual MACs

| 1: | Check D against the checkpoint; assert that query heads × head width equals the hidden width; enumerate attention and MLP blocks |
|---|---|
| 2: | Derive pruning rungs per block type from the ladder rules (Section 3.4.5) |
| 3: | Run f on Xcal; accumulate Hs ← Σ x xT for every input space s |
| 4: | for each block b do |
| 5: | for each matrix W in b do |
| 6: | H ← Hs(*W*) + λd · mean(diag Hs(*W*)) · I   {own input space} |
| 7: | end for |
| 8: | {Operator A: greedy OBS} |
| 9: | while deepest rung of b not reached do |
| 10: | Score every remaining group G by sG (Eq. 3.5); remove the lowest |
| 11: | Compensate retained weights (Eq. 3.6); downdate H−1 |
| 12: | if the removed count equals a rung then store snapshot and kept indices |
| 13: | end while |
| 14: | {Operator B: whitened SVD} |
| 15: | for each matrix W in scope do |
| 16: | S ← Cholesky(H); U, Σ, V ← SVD(W S); store factors once |
| 17: | end for |
| 18: | for each pruning rung k do |
| 19: | rk ← shared rank whose block MACs match the pruning candidate at rung k |
| 20: | if \|MACsSVD − MACsOBS\| < 0.1% of block then add SVD entry at rung k |
| 21: | end for |
| 22: | Record actual MACs of every entry from its executable shapes |
| 23: | end for |
| 24: | Verify: dense round trip; stored MACs = recomputed MACs; operator unit tests |
| 25: | Write entries and manifest atomically under the new version |
| 26: | return 𝒟 |

Before a database is used, the following checks must pass. A dense allocation run through the compressed forward path reproduces the dense model. Stored MACs equal the MACs recomputed from the shapes, and the dense totals equal Table 3.2. The operator mathematics is unit-tested: the OBS update equals a least-squares refit of the retained columns; the whitened-SVD error equals the discarded singular values; removing *gate* and *up* rows equals zeroing the matching *down* columns; removing a head equals zeroing its *o* columns, including when the retained heads are unevenly spread across key-value groups; each matrix is whitened with its own input space; and cached generation gives the same output as a full forward pass.

All evaluations run through the Hugging Face Transformers (Wolf et al., 2020) Qwen2 forward pass in PyTorch (Paszke et al., 2019), with rotary embeddings, biases, and the attention kernel unchanged. Pruned attention blocks use an adapted attention module that gathers each retained query head's original key-value head; on a dense block it is bit-identical to the stock module, and the equivalence is tested per block in bfloat16.

## 3.5 The EvoHybrid-SLM Search Engine

**Purpose.** The search selects, for every block, one operator and one rung from the database, under the band of Equation 3.3, using forward passes only. It is an elitist (1+λ) evolutionary search with level-switch mutation (Sieberling et al., 2024; Tang et al., 2025), extended with an operator gene and a mutation that moves budget between block types. The convergence guarantee of Sieberling et al. (2024) assumes a linear fitness and uniform steps; neither holds here, so it is not invoked.

### 3.5.1 Chromosome Representation and Candidate Mapping

An allocation (chromosome) is a vector of *N* genes, one per block — *N* = 48 for the 0.5B model, one attention block and one MLP block in each of its 24 layers. Each gene *g*i = (*o*i, *k*i) holds an operator *o*i ∈ {OBS, SVD} and a rung *k*i. Rung 0 means that the block is left dense, and a dense gene's operator slot is set to dense as well, so a block that is not compressed carries no operator choice.

The chromosome stores configuration choices and nothing else. No weight matrix, factor pair, kept-index list or payload is copied into it: gene *i* is an index into the candidate database of Section 3.4, and the compressed weights are read from the database only when a block is instantiated for evaluation. Two integers per block are therefore enough to describe a compressed model, which is why a chromosome can be copied, compared and cached by value. The implementation holds the *N* genes as two parallel integer arrays, one of operator codes and one of rungs.

Gene order follows the layer order of the checkpoint, attention block first: gene 2*l* is the attention block of layer *l* and gene 2*l* + 1 is that layer's MLP block, so gene 0 is the first attention block and gene 47 the last MLP block. The order is the database's own block order, so a gene index and a block name determine each other and no lookup table is needed.

Figure 3.2 follows one chromosome from its genes to the compressed model, and Table 3.6 works through the first six genes of one chromosome. The values in the table are illustrative — they are taken from the 0.5B ladder to show both operators and different rungs side by side — and they are not the output of a search run.

![Figure 3.2](figures/fig3_2.png)

**Figure 3.2.** Chromosome structure and candidate mapping. A chromosome is a vector of 48 genes, one (operator, rung) pair per block. Each gene is resolved through the candidate database to one stored candidate — a payload with its kept dimensions or rank, and its actual counted MACs — and the 48 resolved blocks, together with the uncompressed language-model head, are the compressed model configuration whose cost Equation 3.8 measures.

**Table 3.6.** Gene-to-Candidate Mapping for the First Six Genes of an Illustrative Chromosome

| Gene | Block | Block type | Operator | Rung | Selected candidate (counted MACs) |
|---|---|---|---|---|---|
| g0 | L00 | attention | OBS | 3 | 1,490,944 |
| g1 | L00 | MLP | SVD | 1 | 11,784,960 |
| g2 | L01 | attention | OBS | 2 | 1,605,632 |
| g3 | L01 | MLP | SVD | 2 | 10,488,960 |
| g4 | L02 | attention | OBS | 4 | 1,376,256 |
| g5 | L02 | MLP | SVD | 1 | 11,784,960 |

Two ladder properties fix what a gene may hold. The rung range is the block's own ladder: 0 to 12 for an attention block of the 0.5B model, where each rung removes one of its fourteen query heads, and 0 to 7 for an MLP block, where each rung removes 480 intermediate channels (Section 3.4.5). The operator range is what the arm allows — both operators in every block of the searchable arms, one operator in the prune-only and SVD-only arms — so an arm's operator scope restricts the same data structure rather than replacing it.

The cost of an allocation is the language-model head count plus the stored actual MACs of the chosen entries (Equation 3.8), and an allocation is feasible when that cost satisfies Equation 3.3. Cost is always read from the entries the genes select and never from a nominal level: two genes of the same block type and the same rung can differ in cost when their operators differ, because the paired SVD rank is solved from the prune rung (Section 3.4.5) and can land a few thousand MACs away. At the 20% target, for example, the ceiling is 395,168,972 counted MACs per token and the floor 392,699,165, so a feasible allocation must count between those two values.

$$ M(c) = M_{\mathrm{fixed}} + \sum_i M_i(c_i) \qquad (3.8) $$

### 3.5.2 Fitness

The fitness of an allocation *c* is the mean token-level KL divergence from the dense model *P* to the compressed model *Q*c on search-fitness windows (Equation 3.9), where *T* is the set of scored positions and the inner sum runs over the vocabulary. KL to the dense model is the search objective of Sieberling et al. (2024), who also show that a model-level measure is needed because compression errors do not add up across layers. KL is used because it measures how far the whole output distribution has moved from the dense model, rather than only the probability of the observed token. Dense reference log-probabilities are computed once and cached, or streamed in chunks for the larger stages; vocabulary logits are processed in chunks to stay within memory limits. Nothing in the loop computes a gradient or updates a weight.

$$ F(c) = \frac{1}{|T|}\sum_{t\in T}\sum_{v} P(v \mid x_{<t}) \log \frac{P(v \mid x_{<t})}{Q_c(v \mid x_{<t})} \qquad (3.9) $$

### 3.5.3 Staged Fitness Schedule

A one-rung change typically moves the KL by about 0.0014 nats per token, which a single 8,192-token sample ranks correctly only about 80% of the time (measured as 16, 64, and 128 windows of 512 tokens; the production screening stage reaches the same 8,192 tokens as 32 windows of 256). Measuring every child on a large sample would make the search unaffordable, so the fitness is staged, following the multi-fidelity selection of Sieberling et al. (2024) and Tang et al. (2025), who grow the token count as candidates are eliminated: all λ children are screened on 8,192 tokens (32 windows at 256-token context); the best four are re-scored on 32,768 tokens (the same windows at 512-token context); and the best of those is compared with the parent on 65,536 tokens of a disjoint finalist block. The stage sizes are this study's, set from pilot measurements. On the 0.5B model, these three fidelities rank a one-rung change correctly 80%, 93%, and 100% of the time. The parent-versus-finalist decision is therefore made on data the screening stage never saw.

### 3.5.4 Initialization, Mutation, and Selection

Every operation in this subsection acts on the same object, the two-array chromosome of Section 3.5.1, and none of them creates a different representation: an offspring is a copy of its parent in which a few gene values have been rewritten. The operations run in the order below, and Table 3.7 states, for each of them, what it receives, what it changes and what it produces.

Initialization. Three random feasible allocations are drawn. For every block a rung is drawn uniformly from that block's ladder, and wherever the rung is above zero an operator is drawn at random from the operators the arm allows. A raw draw rarely lands inside the band — one MLP rung moves the whole model by about 6.27 percentage points and one attention rung by about 0.56, against a band half a percentage point wide — so each draw is passed through the band repair described below before it counts as a candidate. The three repaired chromosomes are then scored at the screening fidelity of Section 3.5.3, and the draw with the lowest screening fitness becomes the first parent, whose final-stage fitness is measured once. Sampling the initial allocation at random follows Sieberling et al. (2024), and the restart count of three is this study's. The constructed conditions of Section 3.6.1 do not start this way — each is built by its own rule — so their restart count is recorded as one.

Mutation. Each child is produced from the parent by three mutation types, applied in sequence to the same copy: within-type level switches, whose number is drawn from a Poisson(2) distribution clipped to 1–3; a cross-type move, attempted once with probability 0.3; and an operator switch, attempted once with probability 0.3. Each mutation receives the chromosome produced by the previous one and returns a chromosome of the same length in the same two-array form, so one child can carry several changed genes and still be a chromosome of the same kind. No crossover and no recombination are used: the only source of variation is mutation of a single parent, which makes the method a (1+λ) evolution strategy rather than a genetic algorithm. Each attempt is also bounded in redraws — an operation that cannot find a legal change within 40 tries is skipped rather than forced — so a child can carry fewer mutations than were drawn, and, in the limit, none, in which case it is an exact copy of its parent and loses the elitist comparison. The realised counts of each mutation type are recorded per run.

•  Level switch: the mutation receives the current child and one block type, drawn with equal probability. It picks one block of that type whose rung can still rise and a different block of the same type whose rung is above zero, raises the first gene's rung by one and lowers the second's by one. What changes is two rung values, plus the operator of a raised block that was dense, which is drawn at random among the arm's allowed operators; a lowered block whose rung reaches zero has its operator slot set to dense. Because steps are equal within a block type — one attention rung is 114,688 counted MACs and one MLP rung 1,290,240 at 0.5B — the raise and the lower cancel, which is the cost-neutral construction of Sieberling et al. (2024) and Tang et al. (2025). Where the raised block also takes a different operator, the paired SVD rank can differ from the prune entry by up to 6,528 MACs, so the child is checked against the band and rejected if it falls outside it.

•  Cross-type move (probability 0.3): the mutation raises one block type one rung and lowers the other one rung, so it moves counted MACs between attention and MLP. Input is the current child; changed are the two rung values, and then any further genes the band repair moves. One MLP rung is about eleven attention rungs at 0.5B, so the pair does not cancel: the child lands outside the band and the repair absorbs the remainder, which is why this is the only mutation whose output can differ from its parent in more than the two chosen genes. The move is kept only if the MAC total of the raised block type actually changed; if the repair undid the cross-type part of the move, the child is discarded and redrawn, because a within-type result is cheaper to obtain from the level switch and should not consume an evaluation. The split of the budget between attention and MLP is therefore searched rather than fixed, and every run records it at the start and at the end.

•  Operator switch (probability 0.3): one compressed block changes operator at the same rung — before (OBS, 2), after (SVD, 2). Exactly one operator value changes; every rung, and therefore the budget, is preserved, and every other gene is untouched. Two conditions decide whether a switch is made. The first is the pairing condition: for every block type and rung the database stores the largest cost difference between its two operators, and the switch is offered only where that difference is at most 0.1% of the block's dense count — exact at every attention rung of the 0.5B model, at most 0.05% in the MLP (Section 3.4.5) — so a switch cannot move the model further than that fraction of a block. The second is feasibility: the child is checked against the band, and a block whose switch would leave the band is skipped in favour of another candidate block, so an operator switch that cannot be paid for is not applied. In the prune-only and SVD-only arms no block has two allowed operators, so the switch never fires there.

The cross-type move and the operator switch are this study's additions; the level switch is the published mutation. Figure 3.3 shows the three mutations as before-and-after pairs, shading only the genes that change.

![Figure 3.3](figures/fig3_3.png)

**Figure 3.3.** The three mutation operations, before and after. Only the genes that change are shaded. (a) Within-type level switch: two rung values are exchanged inside one block type. (b) Operator switch: one compressed block changes operator at a fixed rung. (c) Cross-type move: one block type rises and the other falls, and the band repair absorbs the remainder.

Band repair. Repair receives a chromosome and returns a chromosome inside the band, or nothing. Its steps are single-rung moves on one block, keeping that block's operator: while the child is above the ceiling a rung is raised, while it is below the floor a rung is lowered, and each step takes the block whose new cost lands closest to the ceiling without crossing either bound. Repair is applied to every random start and to every cross-type child; level-switch and operator-switch children are checked against the band instead, because both are designed to be cost-neutral and a repair would hide whether they were. The procedure is bounded at 4*N* single-rung moves, and a child that still cannot be brought inside is discarded and redrawn.

Offspring and feasibility. A child is a chromosome of the same 48 genes as its parent; mutation rewrites a few values and never adds, removes or reorders a gene. What a child inherits is the parent's whole configuration, so a generation compares complete compressed models that differ in a handful of blocks, and every child that reaches evaluation is inside the band by construction — repaired into it, or rejected before it is scored.

Selection. Elitist (1+λ): the sixteen children of one parent compete, and the finalist — the survivor of the staged schedule — replaces the parent only if its final-stage fitness is strictly lower by more than 10−12; otherwise the parent survives, so the search does not drift along flat regions. Every evaluated allocation is cached by its gene vector, so it is never evaluated twice at the same fidelity. The run stops after 200 generations, or earlier if 40 consecutive generations bring no improvement. The 40-generation rule only caps cost; it is not evidence of convergence, and convergence is judged from the fitness curve each run records. Algorithm 2 gives the full procedure, and Table 3.8 lists every setting with its basis. The 200-generation cap binds: on every 200-generation run recorded so far the best fitness was still falling at the cap, so the cap is reported as a cost limit and no claim of convergence is made.

Table 3.7 states the same operations as data transformations, and Figure 3.4 places them in the order a generation runs them.

**Table 3.7.** Operation-to-Data Mapping of the Search

| Operation | Input | Modification | Output |
|---|---|---|---|
| Initialization | Candidate database, MAC budget | Draw a rung, and an operator above rung 0, for every block; repair each draw into the band | Three feasible parent candidates; the lowest screening fitness becomes the parent |
| Level switch | Child chromosome, one block type | Raise one rung and lower another rung of the same type | Cost-neutral child, or a redraw if it leaves the band |
| Operator switch | Child chromosome | Replace one compressed block's operator at its rung | Child with an unchanged budget, or a skipped switch |
| Cross-type move | Child chromosome | Raise one block type, lower the other, then repair | Child whose attention/MLP split changed, or a redraw |
| Band repair | Child chromosome, band | Apply single-rung moves until the cost is inside the band | Feasible child, or a discarded child |
| Candidate mapping | Feasible child | Resolve each gene to its database entry | 48 entries plus the fixed head, with the cost of Equation 3.8 |
| Fitness | Mapped configuration | Score the KL to the dense model on 8,192, then 32,768, then 65,536 tokens | Final-stage fitness of the finalist |
| Elitist selection | Parent, evaluated finalist | Compare final-stage fitness with a 10⁻¹² margin | Parent for the next generation |

![Figure 3.4](figures/fig3_4.png)

**Figure 3.4.** The evolutionary search workflow. A generation copies the parent into 16 offspring, mutates each copy, checks or repairs each child into the band, maps the genes to database entries, scores the children at three increasing fidelities, and lets only a strictly better finalist replace the parent. The loop returns to offspring generation; there is no crossover.

**Algorithm 2** EvoHybrid-SLM Staged (1+λ) Evolutionary Search

**Require:** Database *𝒟*; target *R*; band *δ*; offspring *λ* = 16; generations *G*max = 200; patience *n*stag = 40; restarts *n*0 = 3; mutation probabilities *p*x = 0.3, *p*op = 0.3; fidelities *F*1 (8,192), *F*2 (32,768), *F*3 (65,536); survivors 4, 1

**Ensure:** Allocation *c** inside the band with the lowest final-stage fitness found

| 1: | Compute the band [Mmax − δM, Mmax] (Eq. 3.2–3.3) |
|---|---|
| 2: | Draw n0 random allocations; repair each into the band |
| 3: | c ← the draw with the lowest fitness; fc ← F3(c) |
| 4: | for g = 1 to Gmax do |
| 5: | for j = 1 to λ do |
| 6: | cj ← c |
| 7: | for m = 1 to clip(Poisson(2), 1, 3) do |
| 8: | cj ← level switch: raise one block, lower one of the same type |
| 9: | end for |
| 10: | if Random(0,1) < px then move one rung between block types, then repair |
| 11: | if Random(0,1) < pop then switch one block's operator at the same rung |
| 12: | if cj cannot be repaired into the band then discard and redraw cj |
| 13: | end for |
| 14: | S1 ← the 4 children with lowest F1   {32 windows, 256-token context} |
| 15: | c′ ← the child in S1 with lowest F2   {64 windows, 512-token context} |
| 16: | if F3(c′) < fc − 10−12 then   {finalist block, disjoint} |
| 17: | c ← c′; fc ← F3(c′) |
| 18: | end if |
| 19: | if no improvement for nstag generations then break |
| 20: | end for |
| 21: | c* ← c |
| 22: | return c* |

**Table 3.8.** Search Configuration

| Setting | Value | Basis |
|---|---|---|
| Genes | 48, one (operator, rung) per block | Tang et al. (2025) granularity plus the operator gene |
| Offspring per generation λ | 16 | EvoPress's lightweight setting (its main configuration uses 64 offspring and it ablates the count, Table 6); fixed here, not tuned |
| Generations / stagnation limit | 200 / 40 | Cost cap that binds; every fitness curve is reported, and no convergence claim is made |
| Initial parent | Best of 3 random feasible allocations | Sieberling et al. (2024); the restart count is this study's |
| Level switches per child | Poisson(2), clipped to 1–3, within one block type | Declared settings, not tuned; the realised counts are reported per run |
| Cross-type move / operator switch | Probability 0.3 each per child | Declared settings, not tuned; the realised counts are reported per run |
| Fitness stages | 16 at 8,192 → 4 at 32,768 → 1 at 65,536 tokens | Sieberling et al. (2024); sizes from pilot (Section 3.5.3) |
| Acceptance | Strictly lower final-stage fitness, 10−12 margin | Elitism (Sieberling et al., 2024) |
| Budget band | 0.5 percentage points of whole-model MACs | This study (Equation 3.3) |
| Seeds | 0, 1, 2 | Section 3.6.2 |

**Run record.** Every run writes one structured record containing the configuration, the database version, the seed, the budget and band, the realized MACs at whole-model and block level, the per-block allocation, the attention/MLP split at the start and at the end of the run, the counts of each mutation type, the fitness history, wall-clock times, peak memory, and the test metrics. The engine is executed from the command line rather than from an interactive session, so that runs are unattended and reproducible from the seed, the configuration, and the database version. Comparability across arms is therefore within one commit: every record carries the code revision that produced it, so a behaviour change that left the configuration hashes unchanged is visible in the record.

## 3.6 Experimental Design and Evaluation

### 3.6.1 Conditions

All conditions are restrictions of the same database and use the same band, splits, and evaluation protocol. The searching conditions also share the fitness schedule, λ, the number of generations, and the seeds; the constructed rows have no search, so the fitness schedule does not apply to them. No baseline gets a wider or narrower operator scope than the hybrid; the SVD-only search uses exactly the hybrid's SVD candidates. The fixed-rule row is a shared-level allocation as well as an operator assignment, so the hybrid-versus-fixed-rule pair answers whether search improves on that assignment, not what the operator assignment alone is worth; the hybrid-versus-OBS-only pair is the one that isolates the operator gene at a searched allocation. The SVD-only search is supporting rather than confirmatory because the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse, so the binding single-operator comparator is OBS-only.

**Table 3.9.** Comparison Conditions

| Condition | Operator choice | Level choice | Search | Purpose |
|---|---|---|---|---|
| Dense reference | None |  |  | Reference for every KL |
| Fixed rule | SVD in attention, OBS in MLP | Shared fraction + budget repair | None | The hand assignment of Li et al. (2024) and Yao & Gultepe (2026) |
| Uniform, all-OBS | OBS everywhere | Shared fraction + budget repair | None | Operator-neutral uniform allocation |
| Uniform, all-SVD | SVD everywhere | Shared fraction + budget repair | None | Operator-neutral uniform allocation |
| Random search | Random |  | Same screening evaluations, no selection | What the evaluation budget buys without selection |
| OBS-only search | OBS only | Searched | Elitist (1+λ) | Single-family search (pruning) |
| SVD-only search | SVD only | Searched | Elitist (1+λ) | Single-family search (low-rank) |
| EvoHybrid-SLM | Searched |  | Elitist (1+λ) | The proposed hybrid search |

**Constructed conditions.** The fixed-rule and uniform conditions are constructed directly from the shared candidate database rather than optimized through evolutionary search. Each begins with a common nominal compression fraction, which is mapped to the largest candidate level of each block that does not exceed that fraction. The resulting allocation is then adjusted through a deterministic budget-repair procedure that moves individual block levels until the counted-MAC band is satisfied, while preserving the condition's operator assignment. A block raised from the dense state during repair receives its assigned operator.

Budget repair is necessary because applying a common fraction across all blocks quantizes the whole-model compression level in increments determined by the candidate ladder. These increments can be substantially wider than the permitted MAC band. Furthermore, the discrete ladder does not always allow exact uniform allocation or an exact budget match. Consequently, the constructed conditions may differ in their realized compression levels. Their actual MAC reductions, the number of blocks moved during repair, their operator assignments, and their resulting allocations are therefore reported alongside their performance. These conditions are referred to as **shared-level initialization with budget repair** and provide controlled references for examining predetermined operator assignments and allocation strategies.

**Random search.** Random search draws from the same candidate space, starts from the same allocation, and is screened on the same tokens per generation as the evolutionary conditions, but no selection steers it: every child is scored at the screening fidelity and the single best screening draw is escalated once through the higher fidelities after the last generation, so its final number is measured under the same protocol as the arms it is compared with. Its selection therefore uses the screening fidelity only, and its selection cost is correspondingly smaller; it is a control for what the evaluation budget buys without selection, not a like-for-like search.

### 3.6.2 Experiments and Runs

**Experiment 1 (main comparison, RQ1).** All conditions of Table 3.9 at 10%, 20%, and 30% whole-model budgets. **Experiment 2 (allocation analysis, RQ2).** For every hybrid run, the operator and rung of each block are tabulated by depth and block type, together with the attention/MLP split of the counted MACs at the start and at the end of the search and its shift; the final allocations are compared block by block with the fixed rule to show where the search agrees with it and where it departs. **Experiment 3 (search effectiveness, RQ3).** The hybrid is compared with the OBS-only and SVD-only searches, which differ from it only by the operator gene, and with random search; the fitness curve of every run is reported. Every operator map is reported next to the attention/MLP split it produced (per_type, init_per_type, attention_share_shift), because the reachable share range of Section 3.4.5 bounds how far the allocation can move.

On Qwen2.5-0.5B, the four searching conditions run with three seeds at each budget (36 runs). The three constructed conditions are deterministic and therefore run once per budget (9 runs), for 45 compressed configurations plus the dense reference. The scale check adds the 20% budget on Qwen2.5-1.5B with one seed: the hybrid, OBS-only, and SVD-only searches plus the fixed rule, four configurations, 49 in total. Based on the measured runtime of a 200-generation staged search on Qwen2.5-0.5B (3.12 hours, re-timed on the current database and code revision), the 36 planned searching runs are estimated at approximately 112 hours on the target machine. The 1.5B scale check adds three searching runs at roughly nine hours each, so the total searching compute is about 140 hours. The per-run figure is a measurement on one seed; the totals are indications of what the grid will cost, not measurements of it.

Power profile by budget. The paired standard error of a method-level gap on these 146 windows is about 0.0048 nats, so a two-sided 95% interval excludes zero only when the gap exceeds about 0.009 nats. The KL that a 0.05-point budget mismatch can manufacture, measured on the fitness split at each budget before the grid, is 0.0011 at 10%, 0.0020 at 20% and 0.0016 at 30% nats; these are the materiality floors of Section 3.6.5. At 10% a real operator effect is expected to sit near the interval's resolution, which is why the 10% cells are the hardest and why a null there is reported as not detected, never as equivalence.

### 3.6.3 Budget Matching

The band of Equation 3.3 guarantees feasibility, not equality. Two conditions inside the same 0.5-point band can differ in realized compression by more than the effect being measured: at a 10% target the band is half a percentage point of the model, which is 5% of the target reduction, and KL is monotone in compression, so a 5% relative difference can exceed the operator effect the study is trying to measure.

Matching is therefore enforced separately, against a **common anchor**: the target budget itself, 10.00, 20.00 or 30.00% of the whole model. Every compared arm must lie within 0.05 percentage points of that anchor (Equation 3.10), which is 2.15 single-block query-head steps on the 0.5B ladder and 1.96 on the 1.5B ladder, so the margin is representable. Because the anchor is also the band's upper bound, a compared arm sits at the anchor or at most 0.05 points below it, and no arm may exceed the budget. Anchoring every arm at the same number, rather than matching each arm to the others, makes the rule independent of which arm is measured first and gives a transitive bound: a pair is compared only if both sides lie inside the margin of the same anchor.

$$ \bigl|M_c(a) - M_{\mathrm{anchor}}\bigr| / M_{\mathrm{dense}} \le 0.0005, \quad \text{for every compared arm } a \qquad (3.10) $$

Matching is applied in a fixed order. An arm that already satisfies the margin is left unadjusted. Otherwise it is brought toward the anchor by a bounded sequence of at most K = 24 deterministic, legal, fitness-blind single-block rung moves, each chosen by cost distance to the anchor (lowest block index first, then the smaller move), never changing the arm's operator restriction and never leaving the feasibility band; no state is revisited, no move is chosen by KL, and no second search is run. Every adjusted configuration is re-evaluated under the full protocol before it enters a table. If no sequence of at most K moves lands inside the margin, the comparison is reported as **unmatched** and no comparative claim is drawn from it. Each compared pair records its target, anchor, both realized reductions, both residuals from the anchor, every move made, whether the margin holds, and any adjustment. The margin is 2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B and occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; the adjustment is the rule that makes the comparison systematic rather than lucky.

Interpolation on a quality-against-realized-MAC curve is supplementary only. It requires at least two measured configurations from the same arm, under the final test protocol and the same context length, with observations that bracket the compared cost; the measured points and the fitted curve are displayed, and an interpolated value is labelled an estimate, never a compressed-model result. A configuration located through the search's own fitness history may be used to choose a point, but its fitness-split KL is not a test observation and cannot enter the curve, because it is measured under staged budgets on a different split and is sequentially biased.

As a diagnostic applied to every pair at every budget, the KL attributable to the residual MAC mismatch is estimated as the local KL-versus-realized-MAC slope measured at that budget, multiplied by the pair's residual, and compared with the observed difference. If the estimated effect of the mismatch is comparable to or larger than the difference, no strong comparative claim is made from that pair and the limitation is reported.

### 3.6.4 Metrics

Table 3.10 defines each metric and the role it plays in the comparison.

**Table 3.10.** Evaluation Metrics

| Metric | Definition | Role |
|---|---|---|
| Test KL divergence | Equation 3.9 on the held-out test windows, divided by the count it sums over (2,048-token context) | Primary; lower is better |
| Test perplexity | exp of the mean negative log-likelihood on the same scored positions and context (Frantar & Alistarh, 2023; Wang et al., 2024) | Primary; lower is better |
| Search fitness | Final-stage fitness on the finalist block | Diagnostic only; never a headline result |
| Realized MAC reduction | Whole-model and block-level, next to the target | Budget compliance |
| Attention/MLP split | Share of counted block MACs in attention, at start and end, and its shift | Allocation analysis (RQ2) |
| Operator map | Operator and rung per block, by depth and type | Allocation analysis (RQ2) |
| Parameter reduction | Retained weight parameters, both SVD factors counted | Compression |
| Checkpoint size | Serialized bytes of the compressed model | Compression |
| Resource use | Wall-clock time and peak GPU and host memory with each search run | Feasibility record; not a speed claim |

Test KL and test perplexity are always computed together on identical scored positions, and the search never sees the test windows. As a check that the evaluation is wired correctly, the dense Qwen2.5-0.5B model must reproduce its known test perplexity under this protocol (13.08 at a 2,048-token context) before any compressed result is read.

Zero-shot accuracy is a supporting measure rather than a result of this phase: ARC-Easy, ARC-Challenge, PIQA, HellaSwag, and WinoGrande are the approved subset (Clark et al., 2018; Bisk et al., 2020; Zellers et al., 2019; Sakaguchi et al., 2020), run through one fixed harness and prompt template identical for the dense and the compressed models (Gao et al., 2024), and execution is deferred until the compression matrix is complete so that it cannot delay it. It is never used as a search objective.

### 3.6.5 Statistical Analysis and Decision Rule

The statistical analysis determines whether EvoHybrid achieves better compression-quality trade-offs than the single-operator and fixed-rule alternatives at matched counted-MAC budgets. The primary metric is held-out test KL divergence to the dense model, with lower values indicating better preservation of the dense model's output distribution. The confirmatory comparisons are EvoHybrid against the fixed attention-SVD/MLP-OBS assignment and EvoHybrid against the OBS-only search, the two confirmatory comparisons this study declares in advance (Section 3.6.5). The SVD-only search, the two uniform allocations, and random search are reported as supporting comparisons: they establish what searching within one operator family and what budget-respecting allocation achieve, and they do not carry the confirmatory claim.

**Paired evaluation.** All conditions are evaluated on the same 146 held-out WikiText-2 test windows, with identical token positions and a 2,048-token context: 298,862 scored positions, 2,047 per window. Comparisons are therefore paired, and the unit of inference is the window-level difference in test KL. For window *i*,

$$ d_i = \mathrm{KL}_i(\text{EvoHybrid}) - \mathrm{KL}_i(\text{Comparator}) \qquad (3.11) $$

and the overall difference is the mean of the per-window differences,

$$ \Delta\mathrm{KL} = \frac{1}{N}\sum_{i=1}^{N} d_i, \qquad N = 146 \qquad (3.12) $$

A negative value means that EvoHybrid is closer to the dense model than the comparator; a positive value favours the comparator. Because every window contributes the same 2,047 scored positions to both KL and perplexity, the mean of the per-window differences and the token-weighted difference coincide. Pairing removes the window difficulty common to any two models, which a comparison of absolute KL values would not; the estimate describes the difference between the evaluated allocations on the held-out test stream. The paired standard error and the correlation between the two arms' per-window KL are reported with every pair, because the size of the pairing gain depends on how similar the two allocations are.

**Interval estimation.** Uncertainty in the paired difference is estimated with a circular paired moving-block bootstrap over test windows (Efron & Tibshirani, 1993; Künsch, 1989). Consecutive windows are segments of one continuous stream and are not independent observations: on the held-out stream the lag-1 autocorrelation of per-window KL is about 0.5, most of the dependence is captured within three windows, and a block length of ten still inflates the paired standard error of a method-level gap by about 1.6 relative to the independent case. A block length of ten consecutive windows is adopted, with 10,000 resamples; the same resampled window indices are applied to both models so that pairing is preserved, and the 95% percentile interval of the mean difference is reported. Intervals at block lengths of five and ten windows are reported as a sensitivity check (a length of twenty leaves only seven circular blocks on 146 windows, so it is not informative); the dependence characteristics are re-verified on the final data. The paired interval is the only interval reported for an arm comparison.

**Search variability.** EvoHybrid is run with three evolutionary seeds, which produce different allocations and therefore different candidate answers. For each comparator and budget the paired difference and its interval are reported separately for each seed, together with the mean and range over seeds and each seed's allocation. The three seeds are not independent evaluation replications, because all three are scored on the same held-out windows; intervals are computed over windows for each allocation, and no interval is computed across the three seed results.

**Decision rule.** Statistical evidence of improvement requires the paired 95% interval to lie entirely below zero. Because the search is stochastic, the improvement must also survive search variability: the interval must lie entirely below zero for each of the three seeds, not merely give a negative point estimate. A cell in which the seeds disagree in sign is reported as allocation-dependent rather than as a win, and a cell whose interval includes zero is reported as no detected difference. A difference is material when the seed-mean difference is more negative than a materiality floor: an effect no larger than the KL the 0.05-point matching margin of Section 3.6.3 can manufacture (measured at each budget on the fitness split before the grid) is reported as detected but not attributable to the operator, because a budget mismatch of that size can produce it. The floor is a bound on what may be claimed, not a claim about practical importance; the effect sizes at which each budget could plausibly separate these operators are discussed in Section 3.6.2. The three-part ladder is therefore: (i) the paired interval excludes zero for each seed; (ii) the seed-mean difference is more negative than minus the floor; (iii) the sign agrees in all three seeds and in the mean. A constructed comparator is evaluated once and compared with each hybrid seed, because it is a fixed rule rather than a search. The all-seeds conjunction is conservative: a real effect of two standard errors is detected in all three seeds about 14% of the time, so a cell that fails to reject does not establish that the two operators are equivalent.

The confirmatory comparisons are made at the three adopted whole-model targets of 10%, 20%, and 30%, under the matching rule of Section 3.6.3: a pair that cannot be brought inside the 0.05-point margin is reported unmatched and is not interpreted as a matched-budget comparison. Within a budget the claim is an intersection, since EvoHybrid must beat both confirmatory comparators, and each cell additionally requires the agreement of three seeds, so no further multiplicity correction is applied within a budget. A statement that spans budgets, such as a claim that EvoHybrid beats a comparator at some budget, carries a Holm adjustment across the three budgets and is always accompanied by the results at all three. Results are reported for every budget and every seed, including the cases in which EvoHybrid does not outperform a comparator. This study declares its negative outcome in advance: the research question is answered negatively if no budget yields a win against both confirmatory comparators under the rule above.

**Perplexity.** WikiText-2 perplexity is reported as a secondary quality metric and as a point of comparison with related compression studies; it is evaluated on the same windows at the same context. Differences in log-perplexity are differences in average token negative log-likelihood, in nats per token,

$$ \Delta \log \mathrm{PPL} = \log\!\left( \mathrm{PPL}_{\text{EvoHybrid}} / \mathrm{PPL}_{\text{Comparator}} \right) \qquad (3.13) $$

This is a different quantity from the paired KL difference. KL divergence remains the primary metric, because it is the quantity the search optimises and the one defined against the dense model; if the two rank the models differently, the conclusion follows KL divergence and the discrepancy is reported. The 1.5B scale check uses one seed and is reported descriptively; it does not enter the decision rule.

All analysis is computed in Python with NumPy directly from the run records, rather than from transcribed numbers: per-window KL and negative log-likelihood for both models, the realised MACs and the matching residual of every arm, each allocation, and the bootstrap seed.

## 3.7 Ethical Considerations and Limitations

**Privacy and consent.** This study will comply with the Data Privacy Act of 2012 (Republic Act 10173), which it does trivially: no human participants are recruited, no personal data are collected, and no survey, interview, or observation of persons forms part of the method. The inputs are a publicly released model checkpoint and a public text corpus used under their licences, and the outputs are model weights and run records. Informed consent is therefore not applicable. Run records and databases contain no personal identifiers and will be retained for verification of the reported numbers.

**Limitations.** Table 3.11 lists the limitations of the method and how each is handled.

**Table 3.11.** Limitations and How They Will Be Handled

| Limitation | How it will be handled |
|---|---|
| One family is evaluated; the second model is a direction check | Claims are restricted to Qwen2-style models; 0.5B carries the matrix, and 1.5B is one budget at one seed, reported as a direction check with its block-level cut stated |
| Both operators use the layer-wise objective with identity output curvature | The approximation is shared, so the comparison stays fair; absolute quality is below loss-aware methods, which are named as future work |
| OBS masks are greedy | Described as greedy everywhere; the word "optimal" is never applied to a mask |
| No fine-tuning or recovery | Results describe the training-free regime and are a lower bound for pipelines with recovery |
| Counted MACs are not latency | No speed-up is claimed; latency and throughput are deferred and named as future work |
| WikiText-2 is a single, narrow domain | Zero-shot tasks are approved but deferred; until they are run, the claim is restricted to language-modelling quality on one corpus |
| The ladder is discrete and the band is 0.5 points wide | Realized MACs are reported next to every target, and comparisons require the 0.05-point match of Section 3.6.3; the band admits, the margin compares, and they are different rules |
| The shared-level uniform rows are not strictly uniform after repair | The repair is forced, not chosen; the rows are named accordingly, and the initial fraction, repair count, and rung histogram are printed with each |
| The three constructed rows are not necessarily cost-identical | They share one nominal allocation but report their own realized reductions, so the comparison isolates operator assignment at that allocation |
| Some arm comparisons may be unmatched | The margin occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; unmatched cells are listed with the grid and carry no comparative claim |
| KL to the dense model is a proxy for quality | Paired with perplexity on the same positions; search-split KL is never headlined |
| Evaluation runs in bfloat16 | The dense reference and all compressed models are evaluated in the same precision, so rounding noise is shared |
| Three seeds | Used to report spread; claims rely on paired per-window intervals for each seed |
| 8 GB of GPU memory | Chunked logits, cached or streamed teacher outputs, and staged fitness; peak memory is recorded in every run record |
| Reproduction is "these commands on this machine" | There is no CI or container; each run record carries the software versions and the code revision that produced it, so a result can be traced to the revision that made it |
| The search is run to a cost cap, not to convergence | 200 generations is a cost cap; every fitness curve is reported, and no claim is made that the search converged |
| The random control selects at the screening fidelity only | Stated in Section 3.6.1; its final number is measured at the full test protocol |
| Three seeds bound spread, not power | The all-seeds conjunction's power cost is stated in Section 3.6.5, and a null is reported as not detected, not as equivalence |
| Attention compression is priced below its executed cost | Stated in Section 3.2.2; no speed-up is claimed, and the attention/MLP allocation is interpreted in the counted currency |

The framework is a methodological and empirical study of training-free, block-level operator selection under matched counted-MAC budgets. It is not evidence that one operator family is better in general, not a claim of state-of-the-art compression, and not a statement about architectures beyond the family evaluated. The activities in Sections 3.2 to 3.6 are scheduled in Chapter 4, Calendar of Activities, under the same phase names.

## References Cited in This Chapter

Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 4895–4901). Association for Computational Linguistics.

Bisk, Y., Zellers, R., Le Bras, R., Gao, J., & Choi, Y. (2020). PIQA: Reasoning about physical commonsense in natural language. *Proceedings of the AAAI Conference on Artificial Intelligence, 34*(05), 7432–7439.

Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 reasoning challenge* (arXiv:1803.05457). arXiv.

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Frantar, E., & Alistarh, D. (2023). *SparseGPT: Massive language models can be accurately pruned in one-shot* (arXiv:2301.00774). arXiv.

Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). *GPTQ: Accurate post-training quantization for generative pre-trained transformers* (arXiv:2210.17323). arXiv.

Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association, 32*(200), 675–701.

Gao, L., Tow, J., Abbasi, B., Biderman, S., Black, S., DiPofi, A., Foster, C., Golding, L., Hsu, J., Le Noac'h, A., Li, H., McDonell, K., Muennighoff, N., Ociepa, C., Phang, J., Reynolds, L., Schoelkopf, H., Skowron, A., Sutawika, L., ... Zou, A. (2024). *A framework for few-shot language model evaluation* [Computer software]. Zenodo.

Hassibi, B., & Stork, D. G. (1993). Second order derivatives for network pruning: Optimal Brain Surgeon. In *Advances in Neural Information Processing Systems 5* (pp. 164–171). Morgan Kaufmann.

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. The Annals of Statistics, 17(3), 1217–1241.

Li, G., Tang, Y., & Zhang, W. (2024). *LoRAP: Transformer sub-layers deserve differentiated structured compression for large language models* (arXiv:2404.09695). arXiv.

Li, Y., Lee, D., Yin, R., & Panda, P. (2026). *Optimal brain decomposition for accurate LLM low-rank approximation* (arXiv:2604.00821). arXiv.

Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models. In *Proceedings of the 5th International Conference on Learning Representations*.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., ... Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).

Qwen Team. (2024). *Qwen2.5 technical report* (arXiv:2412.15115). arXiv.

Safari, M., & Hutter, F. (2026). *SVD-Surgeon: Optimal singular-value surgery for large language model compression* (arXiv:2606.23568). arXiv.

Sakaguchi, K., Le Bras, R., Bhagavatula, C., & Choi, Y. (2020). WinoGrande: An adversarial Winograd schema challenge at scale. *Proceedings of the AAAI Conference on Artificial Intelligence, 34*(05), 8732–8740.

Sieberling, O., Kuznedelev, D., Kurtic, E., & Alistarh, D. (2024). *EvoPress: Accurate dynamic model compression via evolutionary search* (arXiv:2410.14649). arXiv.

Tang, S., Sieberling, O., Kurtic, E., Shen, Z., & Alistarh, D. (2025). *DarwinLM: Evolutionary structured pruning of large language models* (arXiv:2502.07780). arXiv.

van der Ouderaa, T. F. A., Nagel, M., van Baalen, M., Asano, Y. M., & Blankevoort, T. (2023). *The LLM Surgeon* (arXiv:2312.17244). arXiv.

Wang, X., Zheng, Y., Wan, Z., & Zhang, M. (2024). *SVD-LLM: Truncation-aware singular value decomposition for large language model compression* (arXiv:2403.07378). arXiv.

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, J., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., ... Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (pp. 38–45). Association for Computational Linguistics.

Yao, J., & Gultepe, E. (2026). *SPQ: An ensemble technique for large language model compression* (arXiv:2602.18420). arXiv.

Yuan, Z., Shang, Y., Song, Y., Yang, D., Wu, Q., Yan, Y., & Sun, G. (2023). *ASVD: Activation-aware singular value decomposition for compressing large language models* (arXiv:2312.05821). arXiv.

Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., & Choi, Y. (2019). HellaSwag: Can a machine really finish your sentence? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics* (pp. 4791–4800). Association for Computational Linguistics.
