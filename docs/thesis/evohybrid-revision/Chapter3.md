# CHAPTER 3: RESEARCH METHODOLOGY

This chapter specifies how EvoHybrid-SLM will be built and evaluated. The framework chooses a compression operator and level for each searchable block of a small language model under a fixed computational budget. Sections 3.1–3.4 follow the four specific objectives, from data preparation to controlled evaluation.

## Research Design

The study uses a quantitative experimental design with a developmental component. It first constructs a shared database of cost-paired Optimal Brain Surgeon (OBS) pruning and Cholesky-whitened singular value decomposition (SVD) candidates, then tests whether searching the operator as well as the level improves held-out quality. The model, data, candidate database, cost accounting and test protocol are held constant within each comparison. The contribution is the controlled investigation of block-level operator choice, not a new compression operator or a claim of optimal allocation.

### Experimental Setup

The inputs are pinned Qwen2.5 checkpoints (Qwen Team, 2024) and the public WikiText-2 corpus. Qwen2.5-0.5B is the primary model; Qwen2.5-1.5B is a one-budget, one-seed scale check. The reference setup uses one NVIDIA RTX 4060 with 8 GB of graphics memory, PyTorch and Hugging Face Transformers (Paszke et al., 2019; Wolf et al., 2020). Model execution uses bfloat16. Distributed fitness evaluation is an engineering option, not a separate experimental condition (§3.3.5).

For Objective 1, covariance calibration and search fitness use separate portions of the training stream, while final evaluation uses the official test stream. The split identities are fixed before candidate construction, checked for overlap and reused across conditions. Neither model training nor fine-tuning is performed, and no human participants are recruited.

### Overview of the Proposed Framework

Figure 3.1 shows the data flow. Calibration determines the candidate payloads. Search-fitness windows rank model configurations assembled from those payloads. Only frozen configurations, including any fitness-blind budget adjustments, are evaluated on the test windows. Table 3.1 maps the objectives to their outputs and checks.

FIG fig3_1_architecture.png|Figure 3.1. EvoHybrid-SLM architecture and the separation of calibration, search fitness and final test data.

TBL Table 3.1. Specific objectives, outputs and verification.

| Specific objective | Section | Output and verification |
|---|---|---|
| 1. Gather, prepare and isolate the data splits | 3.1 | Recorded windows; assert disjointness and assess calibration stability per measured pair. |
| 2. Design and construct the offline candidate database | 3.2 | Versioned OBS and SVD entries; verify reconstruction, legal shapes and costs. |
| 3. Design and implement the EvoHybrid-SLM search engine | 3.3 | Seeded feasible allocations and fitness histories; record mutation outcomes and check the budget before scoring. |
| 4. Evaluate and compare the compressed models against the baselines | 3.4 | Quality, cost and allocation records; verify cost matching and report paired uncertainty. |

## 3.1 Data Preparation and Split Isolation

### 3.1.1 Dataset and Preprocessing

The study uses the raw version of WikiText-2 (Merity et al., 2017). Text records within each official split are joined with blank lines and tokenized separately using the shared Qwen2.5 tokenizer, without additional filtering or deduplication. The training token stream is cut into non-overlapping 512-token windows. The test stream retains corpus order and is segmented independently (§3.4.4).

### 3.1.2 Data Split Construction

A single permutation of training-window indices with split seed 0 assigns consecutive, disjoint blocks to covariance calibration, early fitness and finalist fitness. Screening uses the first 256 tokens of the first 32 early-fitness windows; the mid stage reuses those windows at full length and adds the remaining early-fitness windows. The finalist block is disjoint from both calibration and early fitness. The run records the window identities and checks isolation. Table 3.2 gives the window counts; fitness token counts include all positions, whereas test metrics score next-token predictions only.

TBL Table 3.2. WikiText-2 window allocation and use.

| Data | Source and windows | Positions | Use |
|---|---|---:|---|
| Covariance | Train, 256 × 512 | 131,072 | Collect input activation statistics. |
| Screening | Early fitness, 32 × 256 | 8,192 | Rank initial draws and screen offspring. |
| Mid stage | Same block, 64 × 512 | 32,768 | Re-rank screening survivors. |
| Finalist | Separate fitness block, 128 × 512 | 65,536 | Compare parent and finalist. |
| Test | Official test stream, 146 complete windows × 2,048 | 298,862 scored | Report held-out quality only. |

### 3.1.3 Calibration Size and Acceptance Criterion

The adopted calibration sample is 256 windows at 512 tokens. Stability is assessed on Qwen2.5-0.5B by comparing the whitened-SVD reconstruction residual on nested samples of 128 and 256 windows at the probe rungs (three query heads or 960 MLP channels removed by the cost-paired pruning candidate). The relative residual change must be below 3% for a measured matrix/input-space pair to satisfy the criterion. This is a per-pair criterion, not a universal pass: the final layer's attention output projection input is an exception. Appendix 3.A reports the individual outcomes, the basis for retaining the sample and the matched-token sensitivity comparison of 512- and 2,048-token calibration windows. The latter uses different sampled text and does not establish that longer calibration improves held-out model quality.

## 3.2 Design and Construction of the Candidate Database

### 3.2.1 Model Geometry and Compression Scope

Both checkpoints use the grouped-query attention and gated multilayer perceptron (MLP) layout described in §2.6.1. The declared geometry must match the loaded checkpoint. Each transformer layer contributes one attention block and one MLP block. Both operators may modify the query and output projections ($q$, $o$) and the MLP gate, up and down projections. The key and value projections ($k$, $v$), embeddings and language-model head remain unchanged. Table 3.3 gives the registered geometries and dense costs.

TBL Table 3.3. Model geometry and dense counted MACs per token.

| Quantity | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---:|---:|
| Layers / hidden width / MLP width | 24 / 896 / 4,864 | 28 / 1,536 / 8,960 |
| Query heads / key-value heads / head width | 14 / 2 / 64 | 12 / 2 / 128 |
| Searchable blocks | 48 | 56 |
| Attention block | 1,835,008 | 5,505,024 |
| MLP block | 13,074,432 | 41,287,680 |
| All searchable blocks | 357,826,560 | 1,310,195,712 |
| Fixed language-model head | 136,134,656 | 233,373,696 |
| Whole model | 493,961,216 | 1,543,569,408 |

### 3.2.2 Computational Budget and Feasibility

The budget counts linear-projection multiply-accumulate operations (MACs) per processed token using the shapes in §2.6.2. It includes $q$, $k$, $v$, $o$, gate, up, down and the language-model head. It excludes bias operations, embedding lookup, attention score and weighted-value products, normalization, activation functions, softmax, rotary position embeddings and residual additions. A pruned query head also removes attention products that are not credited; factorizing $q$ and $o$ leaves those products intact. Equal counted cost therefore does not guarantee equal executed work, latency or throughput. Appendix 3.C gives the context-dependent accounting and shows the correspondence to projection weight counts under the same exclusions.

Let $M$ be the dense whole-model count, $L$ the fixed head count, $B=M-L$ the dense searchable-block count, and $R$ the whole-model reduction target. The integer ceiling $M_{\max}$ and its implied block reduction $R_B$ are:

EQ (3.1) M_{\max}=\lfloor(1-R)M\rfloor,\qquad R_B=1-\frac{M_{\max}-L}{B}.

The 10%, 20% and 30% targets imply cuts of 13.80%, 27.61% and 41.41% within the 0.5B blocks, respectively, and 11.78%, 23.56% and 35.34% within the 1.5B blocks. These targets define the experimental scope rather than the method's compression limit.

The cost $M(c)$ of allocation $c$ uses the actual stored cost $M_i(c_i)$ of each chosen entry, including the fixed projections inside attention blocks. The feasibility width is 0.5 percentage points of the dense whole-model count:

EQ (3.2) \lfloor M_{\max}-0.005M\rfloor\le M(c)=L+\sum_i M_i(c_i)\le M_{\max}.

The ceiling prevents undercompression; the lower edge limits overcompression. The band admits allocations but does not establish comparative fairness. Section 3.4.3 sets the tighter comparison margin.

### 3.2.3 Covariance Collection

Dense forward passes on the covariance split accumulate mean uncentered input Gram matrices, $H=\sum_t x_t x_t^{\mathsf T}/N$, with $N$ calibration positions. Per layer, the four distinct spaces are the attention input for $q$, the attention output for $o$, the MLP input shared by gate and up, and the intermediate activation for down. Covariances are paired by input space, not by width. Both operators use the shared local reconstruction objective with identity output curvature (§2.6.3), not a Hessian of the end-to-end language-model loss. The build damps each Gram matrix by 1% of its mean diagonal and performs the operator decompositions in float64; Appendix 3.F specifies the numerical settings.

### 3.2.4 OBS Candidate Generation

The build applies group saliency and closed-form compensation from §2.6.4 (Hassibi & Stork, 1993; Tang et al., 2025). MLP pruning removes groups of 32 intermediate channels: columns of down and the corresponding gate and up rows. Attention pruning removes one query head at a time: columns of $o$ and the corresponding rows and bias entries of $q$. Each key-value group retains at least one query head, and retained heads preserve their original key-value assignment. The remaining columns of down or $o$ are compensated; removing the corresponding upstream rows adds no separate approximation beyond removing those output columns. At each step the build removes the lowest-saliency legal group, downdates the inverse covariance and re-scores on the corrected weights. One nested greedy sequence supplies all rung snapshots; it does not optimize over all masks at a given size.

### 3.2.5 Whitened SVD Candidate Generation

Each eligible matrix is whitened with the Cholesky factor of its own damped covariance and decomposed as in §2.6.5 (Wang et al., 2024). The stored factor convention places the retained singular values entirely on the left factor and applies inverse whitening on the right. The factors are stored in bfloat16 and sliced to serve each retained rank; there is no sequential update or fine-tuning. One integer rank is shared across the eligible matrices of a block at a rung, chosen to make the executed factor shapes as close in counted cost as possible to the paired OBS candidate.

### 3.2.6 Cost-Matched Compression Ladder

Rung 0 denotes the dense block and has no separate payload. Each non-dense attention rung removes one query head down to one retained head per key-value group. Each MLP rung increases removal by 10% of intermediate width rounded to a multiple of 32; the deepest rung keeps at least 30% of the width, without a separate remainder rung. These floors restrict the search space, not the quality of its output. Table 3.4 gives the resulting ladder.

TBL Table 3.4. Compression ladder by model and block type.

| Quantity | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---:|---:|
| MLP channels removed per rung | 480 | 896 |
| Non-dense MLP rungs / channels retained at deepest rung | 7 / 1,504 | 7 / 2,688 |
| Query heads removed per rung | 1 | 1 |
| Non-dense attention rungs / heads retained at deepest rung | 12 / 2 | 10 / 2 |

The SVD–OBS cost gap must be less than 0.1% of the dense block cost for the rung to offer both operators. Attention pairing is exact for the registered geometries; MLP pairing is subject to integer-rank quantization. The actual costs, not the rung labels, determine feasibility. MLP steps cost substantially more than attention steps, and each type's ladder bounds the possible attention–MLP allocation split. Appendix 3.C gives pairing residuals, storage and reachability calculations.

### 3.2.7 Database Storage and Verification

Each entry identifies its block, operator, rung, kept indices or rank, payload or factor reference, and counted MACs from executable shapes. The database is written atomically and versioned against the checkpoint geometry, calibration and build settings. A mismatched manifest is refused. Candidate evaluation reconstructs the selected blocks inside the Transformers forward path; for uneven retained query-head sets, the attention adapter gathers the original key-value heads and reuses the framework's rotary and cache primitives.

The verification gates are dense round-trip equivalence, stored versus recomputed costs, input-space pairing, operator identities and retained-head and cache equivalence (Appendix 3.D). In particular, the OBS update is checked against the retained-column least-squares refit, and the squared whitened-SVD residual against the sum of squared discarded singular values. Algorithm 3.1 summarizes construction.

**Algorithm 3.1. Candidate database construction**

```text
Verify checkpoint geometry; derive the legal pruning ladders.
Collect and damp the Gram matrix for each input space.
For each attention or MLP block:
    Greedily remove legal groups by OBS saliency.
    After each removal, compensate weights and downdate the inverse.
    At each rung, save the corrected output weights and kept indices.
    Whiten and decompose each eligible matrix; store its factors once.
    For each pruning rung, find the nearest legal shared SVD rank by cost.
    Admit paired entries only if their actual cost gap passes the pairing rule.
Verify the entries and dense round trip; write the versioned database.
```

## 3.3 Design and Implementation of EvoHybrid-SLM

### 3.3.1 Chromosome Representation and Mapping

EvoHybrid-SLM instantiates the elitist $(1+\lambda)$ strategy discussed in §2.6.6 (Sieberling et al., 2024; Tang et al., 2025). A chromosome has one $(\text{operator},\text{rung})$ gene per block, ordered by layer with attention before MLP. Rung 0 has a canonical dense code. Each other gene resolves to one database entry permitted by the arm; no weights are stored in the chromosome. The whole-model cost is given by Equation (3.2). One parent produces each generation, without crossover.

### 3.3.2 Fitness Evaluation

Fitness is the mean token-level forward Kullback–Leibler (KL) divergence from the dense reference distribution to the reconstructed candidate distribution (§2.6.7), in nats per position on the applicable search-fitness windows. Lower is better. Dense reference outputs are cached or streamed, according to the stage; the candidate is evaluated with forward passes only. Local reconstruction scores do not select the parent or rank offspring. Appendix 3.E records the batch, chunk and precision settings.

### 3.3.3 Staged Fitness Schedule

Measuring every proposal at the largest fidelity would multiply the cost of search. Each generation screens up to 16 children, re-scores the best four at the mid stage and scores the best mid-stage child on the disjoint finalist block, as configured in Table 3.2. The parent is compared using its score on that same finalist block. Cached scores are indexed by chromosome and stage, and ties in ranking follow submission order. The finalist block was not used for screening, but it is reused across generations and remains search data. Appendix 3.B gives the pilot rationale and its limitations; agreement with the largest pilot sample is not a guarantee of correct ranking.

### 3.3.4 Initialization, Mutation, and Selection

Initialization draws rungs uniformly from each block's ladder and operators uniformly from the arm's eligible set for non-dense rungs. Each draw undergoes feasibility repair if needed. The lowest screening KL of three feasible draws supplies the first parent, whose finalist-stage score is measured before evolution. In the main staged grid, evolutionary arms share the selected reference start for each target and seed; restricted arms retain rungs at first, substitute allowed operators, and repair if necessary. A shared reference therefore need not produce identical executable models across arms.

A within-type switch picks attention or MLP with equal probability and raises one eligible block by one rung while lowering a different block of that type. Nominal costs cancel within a type, but the actual cost is checked. A cross-type move instead raises one type by one rung and lowers the other by one; unequal rung sizes can require repair and make the two directions behave differently. The move is retained only if it is feasible and the raised type's MAC total differs from its pre-move total. A same-rung operator switch changes one non-dense gene only where the pairing check and actual feasibility both hold. A gene returning to rung 0 loses its operator; a mutation raising it from dense draws an allowed operator. In single-operator arms, the operator switch cannot fire.

Band repair uses no fitness. If above the ceiling it considers one-rung increases in compression; if below the floor it considers one-rung decreases. It picks the legal move closest to the ceiling without crossing the opposite edge, preserving arm restrictions. Unsuccessful cross-type proposals are resampled within the attempt limit; a failed operation leaves the child unchanged. This is not the separate post-search matching procedure in §3.4.3.

Table 3.5 gives the operational limits; Appendix 3.F gives their selection bases. The generation cap and stagnation patience limit cost, not convergence. A run records configuration and revision, database version, seed, realized whole-model and block costs, allocation, the initial and final attention–MLP split and its shift, mutation outcomes by type and cross-type direction, stage scores and resources.

TBL Table 3.5. Staged evolutionary search settings.

| Setting | Value |
|---|---|
| Initialization | Best of 3 repaired random draws by screening KL |
| Within-type switches per child | Poisson mean 2, clipped to 1–3 |
| Cross-type move / operator switch | Independently attempted at probability 0.30 each |
| Mutation retry cap | Up to 40 attempts per operation |
| Band repair cap | Up to $4N$ individual rung moves for $N$ searchable blocks |
| Offspring / generations / patience | 16 / 200 / 40 generations without acceptance |
| Elitist acceptance | Finalist KL strictly below parent KL minus $10^{-12}$ |
| Main-grid search seeds | 0, 1, 2 |

**Algorithm 3.2. Staged EvoHybrid-SLM search**

```text
Initialize a feasible parent; evaluate its finalist KL.
Until the generation cap or stagnation limit:
    Form 16 children from the current parent.
    For each child, in order:
        Attempt the sampled number of within-type switches.
        With the configured probability, try the one-rung cross-type move;
            repair if needed and retain only a feasible type-cost change.
        With the configured probability, try a feasible paired operator switch.
        Confirm feasibility before submitting the child.
    Screen the batch and re-score the best 4 at mid fidelity.
    Score the best mid-stage child on the finalist block.
    Replace the parent only if finalist KL clears the acceptance margin.
    Record the decision, stage results and stopping counters.
Return the parent and run record.
```

### 3.3.5 Distributed Fitness Evaluation and Reproducibility

An optional Ray backend (Moritz et al., 2018) distributes fitness forwards over persistent GPU workers. The coordinator alone owns random draws, chromosomes, the stage cache, ranking and acceptance. Workers load their local checkpoint, database and fitness windows and return stage scores. The coordinator waits for the complete batch and ranks in submission order for tied scores; late completion does not alter that ordering. Compatibility checks protect inputs and software provenance. Failed tasks may be retried; unresolved failures stop the stage before ranking rather than dropping a candidate or substituting a score.

Short two-GPU engineering trials and fixed-allocation replays exercised the distributed path. They also found worker-dependent fitness; preserving the algorithm's logical order does not guarantee identical numerical rankings or trajectories. Stage-aware dispatch and optional independent replay do not define the primary methodology. Where used, replay is recorded separately and does not replace the original search score. Comparisons use one recorded backend configuration, with effective hardware, software, batching and chunking retained in run records. Appendix 3.E documents validation scope, compatibility, retries and benchmarks. Short trials do not establish an end-to-end grid speedup.

## 3.4 Experimental Evaluation and Comparison

### 3.4.1 Comparison Conditions

All compressed conditions draw from the same database and satisfy the same feasibility and comparison rules. The fixed rule captures the assignment used to motivate hand-designed hybrids (Li et al., 2024; Yao & Gultepe, 2026), not a reimplementation of those pipelines. Table 3.6 defines the conditions.

TBL Table 3.6. Comparison conditions and their roles.

| Condition | Operator restriction and level selection | Role |
|---|---|---|
| Dense reference | Uncompressed checkpoint | Reference distribution for KL. |
| Fixed rule | Attention SVD and MLP OBS; shared-level initialization with budget repair | Confirmatory constructed comparator. |
| Uniform OBS | OBS throughout; shared-level initialization with budget repair | Supporting constructed control. |
| Uniform SVD | SVD throughout; shared-level initialization with budget repair | Supporting constructed control. |
| OBS-only search | OBS throughout; staged evolutionary level search | Confirmatory searched comparator. |
| SVD-only search | SVD throughout; staged evolutionary level search | Supporting searched comparator. |
| Random search | Both operators and all legal rungs; draws not steered by fitness | Supporting non-adaptive control. |
| EvoHybrid-SLM | Both operators and rungs searched by staged evolution | Proposed framework. |

The three constructed arms snap a common nominal compression fraction down to the largest permitted rung not exceeding it in each block. The deterministic choice favors the feasible shared-fraction allocation closest to the ceiling, or the closest allocation before repair if none is feasible. Repair preserves the named assignment, so these allocations need not remain uniform. Report the initial fraction, repair count, rung histogram, assignments and realized cost. Fixed-rule versus hybrid compares a constructed assignment and allocation with a searched one; OBS-only versus hybrid compares searches with and without the mixed operator space.

Random search makes independent random proposals with the same screening fidelity and nominal offspring and generation caps. The best four screening candidates form a terminal pool, and the lowest finalist-stage KL in that pool identifies the selected allocation. Fitness does not steer future proposals. This control spends much less on higher-fidelity evaluations than evolution and is not a wall-clock-matched comparison.

### 3.4.2 Experimental Runs

The main comparison (RQ1) evaluates the 0.5B conditions at 10%, 20% and 30% whole-model targets: four searching arms with seeds 0, 1 and 2 (36 runs), and three deterministic constructed arms once per target (9 runs). This gives 45 compressed configurations plus the dense reference. The descriptive 1.5B direction check at 20%, seed 0 for the searching arms, adds hybrid, OBS-only, SVD-only and fixed-rule configurations: 49 compressed configurations across both models before any matching re-evaluations. The scale check does not enter inference.

The allocation analysis (RQ2) reports hybrid operator and rung by layer and type, the initial and final attention share of counted block MACs and its shift, and agreement with the fixed rule. The search analysis (RQ3) compares hybrid with single-operator search, the constructed controls and random search, with fitness trajectories and evaluation counts labeled by fidelity. Runtime and peak memory characterize feasibility and are not measures of deployed inference speed.

### 3.4.3 Budget Matching

The anchor is the common target's MAC ceiling. Each compared allocation must be at or below that ceiling and within 0.05 percentage points of the dense whole-model count from it, independent of other arms:

EQ (3.3) \frac{M_{\max}-M(c)}{M}\le 0.0005,\qquad M(c)\le M_{\max}.

The implementation rounds the comparison tolerance to the nearest integer MAC. Leave already matched allocations unchanged. For others, make at most 24 deterministic, one-block, one-rung moves. Choose the legal unvisited state closest to the anchor, breaking ties by lowest block index then smaller move. Do not leave the feasibility band, change a non-dense operator directly, violate arm restrictions or use a fitness value. A newly compressed block takes an allowed operator. Freeze the adjusted configuration and evaluate it under the full test protocol. If adjustment fails, report the pair as unmatched and make no matched-budget claim. Record both realized reductions, both anchor residuals, the moves and matching status.

Estimate the KL attributable to each pair's residual cost difference using the local fitness-split KL-versus-MAC slope at that budget. If that estimated effect is comparable to or larger than the observed effect, do not make a strong comparison claim. Any supplementary interpolation must bracket the compared cost with at least two measured configurations from the same arm under the same test protocol and context, show the points and fit, and label the result as an estimate. Search-fitness values are not test observations. Appendix 3.C gives representability and Appendix 3.G gives the statistical sensitivity procedure.

### 3.4.4 Test Protocol and Evaluation Metrics

For frozen configurations, a streamed test pass computes dense-to-candidate KL and next-token negative log-likelihood on the same 146 non-overlapping, 2,048-token windows, with no context carried across windows. The last logit of each window is excluded, so both metrics score 2,047 positions per window. The incomplete tail is not scored. The dense 0.5B perplexity reference of 13.08 at this context is an evaluation wiring check. Test KL is primary; perplexity, the exponential of mean negative log-likelihood, is secondary (§2.6.7). If they disagree, report the discrepancy and use KL for the confirmatory conclusion. Finalist fitness is diagnostic only.

Report realized whole-model and block reductions, the allocation and attention–MLP share, retained weights including both SVD factors, serialized checkpoint size, run wall time and peak GPU and host memory. Zero-shot ARC-Easy, ARC-Challenge, PIQA, HellaSwag and WinoGrande are deferred supporting evaluations, using the same harness and prompt template for dense and compressed models if undertaken (Bisk et al., 2020; Clark et al., 2018; Gao et al., 2024; Sakaguchi et al., 2020; Zellers et al., 2019). No zero-shot task selects a candidate. Deployment latency and throughput are outside the main comparison.

### 3.4.5 Statistical Analysis and Decision Rule

At each budget, the two confirmatory contrasts are EvoHybrid-SLM versus the fixed attention-SVD/MLP-OBS rule and versus OBS-only search. All other contrasts are supporting. In each seed-indexed comparison, pair the same test windows in corpus order; use corresponding seeds for the two searched arms and reuse the deterministic fixed comparator. If $K_{i,H}$ and $K_{i,C}$ are the mean test KL for window $i$ in the hybrid and comparator, the paired difference is:

EQ (3.4) d_i=K_{i,H}-K_{i,C},\qquad \overline d=\frac{1}{146}\sum_{i=1}^{146}d_i.

Negative values favor the hybrid. Equal window lengths make this mean equal to the token-weighted KL gap. Use a paired circular moving-block bootstrap (§2.6.8; Efron & Tibshirani, 1993; Künsch, 1989), with blocks of 10 consecutive windows and 10,000 resamples, wrapping at the stream boundary and trimming each resample to 146 windows. Report the 95% percentile interval, bootstrap standard error and paired per-window correlation; repeat the interval calculation at block length 5 as a sensitivity check. This interval quantifies evaluation uncertainty for fixed allocations. Report effects and intervals per seed, the mean and range across seeds, and the allocations; the seeds share the same evaluation text and are not independent test replications.

A matched contrast is a win only if all three criteria hold: (1) the paired 95% interval lies entirely below zero for every seed; (2) the seed-mean gap is more negative than minus the budget's materiality floor; and (3) all three point estimates and their mean favor the hybrid. The floor is the KL effect of the 0.05-point cost margin, estimated from the local fitness-split slope at each budget before the grid. It bounds attribution to the allocation rather than defining practical importance. Report discordant signs as allocation-dependent, an interval including zero as no detected difference for that seed, and a detected gap within the floor as not attributable at the adopted matching resolution. A null result does not establish equivalence; requiring agreement across all seeds limits power, particularly for small gaps.

A budget supports the confirmatory claim only if both contrasts win. This intersection does not call for a further within-budget multiplicity correction. Any confirmatory claim spanning budgets requires Holm adjustment across the three targets (Holm, 1979), with all targets reported. Such a claim requires calibrated budget-level tests; the within-budget percentile intervals are not themselves Holm inputs (Appendix 3.G). If the complete matched evidence yields no joint win, the confirmatory outcome is negative under the adopted rule. Missing or unmatched required comparisons remain unevaluable; when they prevent ruling out a joint win, report the evidence as incomplete. The analysis uses Python and NumPy from per-window run records, actual MACs, allocation identifiers and a recorded bootstrap seed.

## Ethical Considerations and Limitations

The study uses public artifacts under their applicable licenses and does not recruit participants or collect personal information. Informed consent is not applicable. Experiment records are retained for verification in accordance with the Data Privacy Act of 2012 (Republic Act No. 10173).

The results concern training-free compression of one model family on one text corpus. They do not establish superiority across architectures, downstream tasks, loss-aware operators or recovery pipelines. OBS masks are greedy, the discrete ladder bounds allocation freedom, and a finite search does not demonstrate convergence. Test KL measures agreement with a particular dense model, not correctness in general. Matching and paired inference limit but do not eliminate confounding and uncertainty; unmatched outcomes, calibration exceptions and hardware-dependent fitness are reported explicitly. Counted MACs are not a deployment speed measurement.

## References

Bisk, Y., Zellers, R., Le Bras, R., Gao, J., & Choi, Y. (2020). PIQA: Reasoning about physical commonsense in natural language. Proceedings of the AAAI Conference on Artificial Intelligence, 34(05), 7432–7439.

Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge (arXiv:1803.05457). arXiv.

Efron, B., & Tibshirani, R. J. (1993). An introduction to the bootstrap. Chapman & Hall.

Gao, L., Tow, J., Abbasi, B., Biderman, S., Black, S., DiPofi, A., Foster, C., Golding, L., Hsu, J., Le Noac’h, A., Li, H., McDonell, K., Muennighoff, N., Ociepa, A., Phang, J., Reynolds, L., Schoelkopf, H., Skowron, A., Sutawika, L., … Zou, A. (2024). A framework for few-shot language model evaluation [Computer software]. Zenodo.

Hassibi, B., & Stork, D. G. (1993). Second order derivatives for network pruning: Optimal Brain Surgeon. In Advances in Neural Information Processing Systems 5 (pp. 164–171). Morgan Kaufmann.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.

Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. The Annals of Statistics, 17(3), 1217–1241.

Li, G., Tang, Y., & Zhang, W. (2024). LoRAP: Transformer sub-layers deserve differentiated structured compression for large language models (arXiv:2404.09695). arXiv.

Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models. In Proceedings of the 5th International Conference on Learning Representations.

Moritz, P., Nishihara, R., Wang, S., Tumanov, A., Liaw, R., Liang, E., Elibol, M., Yang, Z., Paul, W., Jordan, M. I., & Stoica, I. (2018). Ray: A distributed framework for emerging AI applications. In 13th USENIX Symposium on Operating Systems Design and Implementation (pp. 561–577).

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems 32 (pp. 8024–8035).

Qwen Team. (2024). Qwen2.5 technical report (arXiv:2412.15115). arXiv.

Republic Act No. 10173. (2012). Data Privacy Act of 2012. Republic of the Philippines.

Sakaguchi, K., Le Bras, R., Bhagavatula, C., & Choi, Y. (2020). WinoGrande: An adversarial Winograd schema challenge at scale. Proceedings of the AAAI Conference on Artificial Intelligence, 34(05), 8732–8740.

Sieberling, O., Kuznedelev, D., Kurtic, E., & Alistarh, D. (2024). EvoPress: Accurate dynamic model compression via evolutionary search (arXiv:2410.14649). arXiv.

Tang, S., Sieberling, O., Kurtic, E., Shen, Z., & Alistarh, D. (2025). DarwinLM: Evolutionary structured pruning of large language models (arXiv:2502.07780). arXiv.

Wang, X., Zheng, Y., Wan, Z., & Zhang, M. (2024). SVD-LLM: Truncation-aware singular value decomposition for large language models (arXiv:2403.07378). arXiv.

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., … Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations (pp. 38–45). Association for Computational Linguistics.

Yao, J., & Gultepe, E. (2026). SPQ: An ensemble technique for large language model compression (arXiv:2602.18420). arXiv.

Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., & Choi, Y. (2019). HellaSwag: Can a machine really finish your sentence? In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (pp. 4791–4800). Association for Computational Linguistics.
