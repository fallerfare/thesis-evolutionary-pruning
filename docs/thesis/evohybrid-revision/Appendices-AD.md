# Appendix 3.A — Calibration Protocol and Validation

## Calibration sample and measurement

This appendix supports Sections 3.1.3 and 3.2.3. Calibration used the raw WikiText-2 training stream (Merity et al., 2017), with rows joined by two newlines and tokenized without additional special tokens. Complete, non-overlapping 512-token windows were permuted with NumPy’s default generator (split seed 0); calibration took the prefix of that permutation. The sample-size probe used Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987` with bfloat16 forwards and NumPy and PyTorch seeds of 0. It compared nested prefixes of 8, 16, 32, 64, 128 and 256 windows (4,096 to 131,072 tokens). The 128-window prefix was checked against the original project split; the recorded 128- and 256-window checksums are `cfb773e0fb0ebf6a` and `49fdd5f7f297fb5f`, respectively. The search-fitness windows and held-out test stream did not enter this measurement.

Dense forward pre-hooks recorded the inputs to the relevant projections. The adapter accumulated outer products in float32 and divided by the number of observed tokens, without mean-centering. Denote this uncentered second moment by $H_n$, where $n$ is the number of windows. The operator metric was $H_{d,n}=H_n+0.01\operatorname{mean}(\operatorname{diag}H_n)I$. The pilot used float64 Cholesky and singular-value calculations. The earlier protocol note describes the unnormalized Gram matrix; multiplying $H_n$ by the token count also scales the proportional damping and therefore leaves the normalized spectral residual unchanged in exact arithmetic. It does not justify interchanging normalized and unnormalized matrices for the reported Frobenius diagnostic.

TBL Table 3.A.1. Input spaces, representative matrices and fixed probe rungs.
| Hooked input space | Matrix tested | Compression depth used to set the rank | Rank |
|---|---|---|---|
| `layer_input` | `q_proj` | Three query heads, attention rung 3 | 352 |
| `o_input` | `o_proj` | Three query heads, attention rung 3 | 352 |
| `mlp_input` | `gate_proj` (shares its input with `up_proj`) | 960 intermediate channels, MLP rung 2 | 607 |
| `intermediate` | `down_proj` | 960 intermediate channels, MLP rung 2 | 607 |

For each of layers 0, 11 and 23, let $S_nS_n^\top=H_{d,n}$ and let $\sigma_j(n)$ be the descending singular values of $WS_n$. The reference residual is the discarded spectral norm in the Frobenius sense (the Euclidean norm of the discarded singular values), relative to the full spectrum. The doubling change is relative to the larger-sample residual, not the smaller residual or the retained spectral energy.

EQ (3.A.1) E(n)=\sqrt{\frac{\sum_{j>r}\sigma_j(n)^2}{\sum_j\sigma_j(n)^2}},\qquad D(n,2n)=100\frac{\left|E(2n)-E(n)\right|}{E(2n)}.

The decision used $D(128,256)<3$ percent for each measured matrix/input-space pair. The range of sample sizes was informed by GPTQ, SparseGPT and SVD-LLM (Frantar et al., 2022; Frantar & Alistarh, 2023; Wang et al., 2024). The 3% was adapted from the calibration-sensitivity discussion in SVD-LLM, which concerns final performance; its application to a local spectral residual is a study-defined diagnostic, not a published universal bound. No aggregate pass rule, covariance-convergence criterion, or alternative absolute-error threshold replaced the per-pair assessment.

## Doubling results and exception

TBL Table 3.A.2. Relative whitened-SVD residuals at 128 and 256 windows; residuals are fractions and change is percent.
| Layer | Matrix / input space | 128 windows | 256 windows | Change (%) | Below 3% |
|---|---|---|---|---|---|
| 0 | q / attention input | 0.00512837 | 0.00514418 | 0.3075 | Yes |
| 0 | o / attention output | 0.02135030 | 0.02152961 | 0.8329 | Yes |
| 0 | gate / MLP input | 0.13814812 | 0.14051350 | 1.6834 | Yes |
| 0 | down / intermediate | 0.16511626 | 0.16735769 | 1.3393 | Yes |
| 11 | q / attention input | 0.05163609 | 0.05173551 | 0.1922 | Yes |
| 11 | o / attention output | 0.08402613 | 0.08496420 | 1.1041 | Yes |
| 11 | gate / MLP input | 0.11787596 | 0.11886086 | 0.8286 | Yes |
| 11 | down / intermediate | 0.20269080 | 0.20378311 | 0.5360 | Yes |
| 23 | q / attention input | 0.07493022 | 0.07575289 | 1.0860 | Yes |
| 23 | o / attention output | 0.06439270 | 0.06926509 | 7.0344 | No |
| 23 | gate / MLP input | 0.10334116 | 0.10627173 | 2.7576 | Yes |
| 23 | down / intermediate | 0.08224041 | 0.08420125 | 2.3288 | Yes |

Eleven of the twelve pairs met the criterion (0.1922–2.7576%); the exception was `L23.o_input`, the input to the final layer’s output projection. Its absolute residual change was approximately 0.004872, but its relative change was 7.0344%. An exploratory 256-to-512-window comparison still found 4.36% drift for that pair; the extension did not repeat all twelve residual measurements. The study adopted 256 windows because the residual changes were small at most measured pairs and further doubling nearly doubled covariance collection time in the extension (9.71 to 18.45 s on the probe setup) without bringing the exceptional pair below 3%. This was a qualified design choice, not a finding of universal stability, a test of all rungs or layers, or evidence of a downstream KL or perplexity improvement. No corresponding stability experiment was established for the 1.5B scale check.

The archive also records Cholesky status, the condition numbers of the 896-wide spaces, Frobenius changes between successive normalized moments, and Jaccard overlap for the probe’s selected channel groups and heads. All 72 Cholesky factorizations in the twelve-space, six-size gate record succeeded. At the final doubling, the relative Frobenius changes were approximately 1.39–7.66%, not below 1%. The selected head sets agreed for the three sampled layers; the selected MLP group overlaps were 0.875, 1.000 and 0.935. These saliency selections are supplementary diagnostics, not a comparison of complete compensated OBS ladders.

## Window-length sensitivity

Probe 26 compared 128 windows of 512 tokens with 32 windows of 2,048 tokens (65,536 input tokens per arm, half the adopted sample). The longer windows came from a fresh segmentation and permutation, seeded with `[0, 2048]`. On the nine pairs with residuals in both arms, the longer-window estimates were smaller, with relative differences of 2.80–15.51% measured against the longer-window values. Head-set overlap was 1.000 in all three sampled layers; the MLP group overlaps were 0.818, 0.714 and 0.875. The largest within-arm half-to-full change was again in `L23.o_input` (7.52% for 512-token windows and 9.45% for 2,048-token windows). The recorded times were 20.55 and 40.08 s for the two probe configurations. Since the windows also contained different sampled text and each residual was measured in its own estimated metric, the results demonstrate sensitivity to the calibration configuration, not a causal benefit of longer context or better downstream quality. This supports retaining the less costly 512-token calibration configuration while evaluating separately at the test context. Prior studies also do not establish one universally preferable calibration length (He & Lin, 2025; Li et al., 2024; Ling et al., 2024).

Evidence: `docs/audit/probes/probe_19_cov_stability_256.py` and `docs/audit/probes/out/probe_19_cov_stability_256_gate.json` (the expanded twelve-pair record, including `gate_proj`); `probe_19b_cov_512.json` and `probe_26_calibration_window_length.json` in the same output directory; decisions D02, D11 and D12 in `docs/vault/decisions/decision_matrix/09_DATA_SPLITS_AND_SAMPLING.md`; freeze item F4 in `14_FREEZE_GATE.md`. The archived numerical records take precedence over earlier rounded summaries.

# Appendix 3.B — Staged Fitness Validation

## Pilot design and observations

This appendix supports Section 3.3.3. Two pilots at the 20% whole-model target on Qwen2.5-0.5B addressed different questions. Probe 15 evaluated a set of 24 feasible candidate allocations on the same 128 fitness windows from an earlier database (`qwen05_probe_v2`). It measured rank and winner agreement of common random subsets with the full-window reference. At nominal 8,192 and 32,768 input tokens, mean Spearman correlation across the 24 allocations was 0.986 and 0.996, respectively, but top-one agreement was only 55.3% and 65.3%. The two disjoint halves of the sample agreed well on the broad ranking (Spearman 0.988) but did not select the same winner. Broad rank agreement therefore did not establish reliable selection among similar candidates.

Probe 18 instead generated 12 distinct offspring from one uniform parent by applying one within-type level-switch mutation per offspring (one block up a rung and a second block down a rung). It measured dense-to-compressed KL for parent and offspring on the same 128 windows of 512 tokens; the pilot’s evaluator scored 511 next-token positions per window. At each nominal fidelity, 400 common subsets drawn without replacement were used to compare the sign of each offspring-minus-parent mean KL with the sign on all 128 windows. The reference parent KL was 0.515322 nats per predictive position. The mean absolute offspring difference was 0.001448; the signed differences ranged from −0.004770 to +0.005018. The comparison is thus about the resolution of small differences, not the average KL of arbitrary models.

TBL Table 3.B.1. Agreement with the full-window reference for 12 one-switch offspring (probe 18).
| Nominal input tokens | 512-token windows | Predictive positions | Sign agreement | Mean paired SE (nats) |
|---|---|---|---|---|
| 2,048 | 4 | 2,044 | 67.58% | 0.002301 |
| 4,096 | 8 | 4,088 | 73.67% | 0.001651 |
| 8,192 | 16 | 8,176 | 79.75% | 0.001197 |
| 16,384 | 32 | 16,352 | 84.71% | 0.000855 |
| 32,768 | 64 | 32,704 | 93.08% | 0.000608 |
| 65,536 | 128 | 65,408 | 100% (self-agreement) | 0.000431 |

At the nominal 8,192-token fidelity the pilot’s mean paired standard error was of the same order as the one-switch differences. At 32,768 tokens sign agreement improved, but the 100% value at 65,536 is agreement with the reference by construction, not evidence of perfect ranking on unseen windows. The reported standard errors summarize the pilot’s within-window paired differences; they do not describe uncertainty across search seeds or replace the test analysis in Appendix 3.G.

## Adopted schedule and strength of evidence

TBL Table 3.B.2. Production fitness schedule for evolutionary search.
| Stage | Evaluated allocations | Window construction | Input tokens | Advances |
|---|---|---|---|---|
| Screen | All generated offspring (16 slots under the default) | First 32 windows of block A, first 256 positions in each | 8,192 | Best four |
| Intermediate | Four screen survivors | All 64 windows of block A, 512 positions in each | 32,768 | Best one |
| Finalist | Best intermediate offspring and current parent (cached when unchanged) | 128 disjoint windows in block B, 512 positions in each | 65,536 | Offspring replaces parent only under the elitist acceptance rule |

The 64-window fitness prefix retained in the database is block A. The staged runner reconstructs the fitness split with 192 windows, verifies the stored prefix and calibration data, and takes the additional 128 windows as block B. The two early stages share data; the finalist block is disjoint from both. Production screening scores all 8,192 positions as 32 shorter prefixes, whereas the 79.75% pilot result used 16 full windows at 512 context and a next-token convention. The pilot supports the scale of the screening budget, not the same agreement probability for the production screen. The finalist block has not been used to screen other offspring in the generation, but it is reused for selection across generations and is not held-out test data. Multi-fidelity selection follows the design principle used by EvoPress and DarwinLM (Sieberling et al., 2024; Tang et al., 2025); the particular stage sizes and survivor counts are study choices.

Validation experiment 6.1 compared flat 8,192-token search and staged search for 200 generations, sharing seed 0 and the same initial chromosome on the earlier v2 database. The finalist decision differed from the screening rule in 30.5% of generations. The archived flat-minus-staged gain on a separate 65,536-input-token evaluation block was 0.01371 nats per token (95% interval 0.01081–0.01646); the run took approximately 0.82 h flat and 3.08 h staged (3.77 times the flat 8K run, not 3.77 times faster than a flat 64K run). This pilot predates the adopted cross-type move, and its decision rule was recorded after the run. It is preliminary evidence for spending more tokens on the final comparison, not a preregistered multi-seed confirmation or evidence of convergence. The later format-3 production smoke checked split separation and staged dispatch at the same schedule; the archived staged re-time is an execution-cost record rather than an independent flat-versus-staged confirmation.

Evidence: `docs/audit/probes/probe_15_fitness_reliability.py`, `probe_18_near_tied.py` and their JSON outputs in `docs/audit/probes/out/`; `docs/audit/experiments/validation_experiments_audit.md`, §6.1; freeze item F3; `src/evohybrid/stages.py` (`fitness_blocks`, `stage_tensors`) and `src/evohybrid/algorithm.py` (`evolve_staged`); `docs/audit/codebase/remediation_report.md`, §6.2.

# Appendix 3.C — Computational Budget and Ladder Derivations

## Counted MACs and the omitted attention products

This appendix supports Sections 3.2.1–3.2.6 and 3.4.3. Let $h$ be hidden width, $I$ intermediate width, $q$ and $k$ the query and key–value head counts, $d$ the head dimension, $L$ the layer count and $V$ vocabulary size. The two checkpoint geometries satisfy $qd=h$. Per layer, the query and output projections each contribute $hqd$, key and value each contribute $hkd$, and gate, up and down each contribute $hI$. With $A$ and $P$ denoting one dense attention and MLP block, respectively, $S$ is the sum for all searchable blocks, $F$ is the fixed language-model head and $M$ is the dense whole-model count.

EQ (3.C.1) A=2h(q+k)d,\qquad P=3hI,\qquad S=L(A+P),\qquad F=hV,\qquad M=S+F.

TBL Table 3.C.1. Dense model geometry and counted linear MACs per processed token.
| Quantity | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| Layers / searchable blocks | 24 / 48 | 28 / 56 |
| Hidden / intermediate width | 896 / 4,864 | 1,536 / 8,960 |
| Query heads / KV heads / head dimension | 14 / 2 / 64 | 12 / 2 / 128 |
| Vocabulary | 151,936 | 151,936 |
| Attention per layer | 1,835,008 | 5,505,024 |
| MLP per layer | 13,074,432 | 41,287,680 |
| Searchable total | 357,826,560 (72.44%) | 1,310,195,712 (84.88%) |
| Fixed output head | 136,134,656 | 233,373,696 |
| Dense whole-model total | 493,961,216 | 1,543,569,408 |

The lookup, biases, attention score and value products, normalization, nonlinearities, softmax, rotary operations and residual additions do not enter this tally. Removing one query head saves $2hd$ counted MACs/token; factorizing the query and output matrices retains their head count. As an illustration, a full-square attention implementation at sequence length $T$ would additionally spend $2Td$ MACs per token per query head on score and value products; counting only the mathematically active entries of a causal triangle yields $(T+1)d$ per token averaged over the sequence. These are operation-count conventions, not a statement about which operations the installed backend executes or an estimate of latency. At 0.5B and $T=2{,}048$, the omitted savings are 262,144 (full square) or 131,136 (causal triangle), so the credited 114,688 is 30.4% or 46.7% of the respective linear-plus-attention saving. At $T=512$, those fractions are 63.6% and 77.7%. The same-rung attention pairing therefore matches linear counts, not total executed work. Counted savings also equal the number of eliminated linear weight coefficients under this convention, but total parameter reduction uses its own denominator and includes parameters outside it.

## Budget conversion and discrete ladders

For target fraction $R$, the whole-model ceiling is $B$; the allowable linear count for the searchable blocks at that ceiling is $B-F$. The one-sided feasibility envelope in reduction space has two integer bounds in cost space. The integer floor is applied as in `contract.budget_band`.

EQ (3.C.2) B=\lfloor(1-R)M\rfloor,\qquad B_{\min}=\lfloor B-0.005M\rfloor,\qquad R_{\mathrm{block}}=\frac{M-B}{S}.

TBL Table 3.C.2. Feasible whole-model cost bounds and minimum searched-block reductions.
| Model | Target | Lower bound | Ceiling | Block reduction at ceiling |
|---|---|---|---|---|
| 0.5B | 10% | 442,095,287 | 444,565,094 | 13.80% |
| 0.5B | 20% | 392,699,165 | 395,168,972 | 27.61% |
| 0.5B | 30% | 343,303,044 | 345,772,851 | 41.41% |
| 1.5B | 10% | 1,381,494,619 | 1,389,212,467 | 11.78% |
| 1.5B | 20% | 1,227,137,678 | 1,234,855,526 | 23.56% |
| 1.5B | 30% | 1,072,780,737 | 1,080,498,585 | 35.34% |

Within the MLP, a 32-channel OBS removal group is distinct from the rung interval. Rungs are spaced by $\Delta=32\operatorname{round}(0.10I/32)$, or 480 and 896 channels, corresponding to 15 and 28 groups and to 9.87% and 10.00% of intermediate width. The last index is $\lfloor0.70I/\Delta\rfloor=7$ for both models; the remaining widths are 1,504 (30.92%) and 2,688 (30.00%). The retention floor is a design constraint, not an identified quality threshold; no partial remainder rung is added. Smaller OBS groups can improve local refitting at fixed counted cost: the three-layer group-size probe at 1,920 removed channels found 5.6–8.5% lower local errors for groups of 8 than for groups of 32. This was not an end-to-end search or held-out comparison; the study uses size 32 for all OBS-enabled conditions (Tang et al., 2025; `docs/audit/methodology/mlp_group_granularity_defense_2026-12-14.md`, probe 28).

An attention rung removes one query head, with at least one query head retained for each KV group. The two models therefore have 12 and 10 compressed attention rungs. For $j$ heads removed and $u$ channels removed, the OBS block costs are as follows; K/V remain dense in each case where relevant.

EQ (3.C.3) A_{\mathrm{OBS}}(j)=2hkd+2h(q-j)d,\qquad P_{\mathrm{OBS}}(u)=3h(I-u).

An attention rung saves 114,688 or 393,216 MACs (0.0232 or 0.0255 whole-model percentage points); a nominal MLP rung saves 1,290,240 or 4,128,768 MACs (0.2612 or 0.2675 points). Thus one cross-type exchange of one rung on each side does not cancel: the respective cost-step ratios are 11.25 and 10.50, before MLP rank rounding. The adopted mutation uses one rung per type and budget-band repair, not a cost-matched multi-head exchange. The latter was rejected following the seed-0, 20% Qwen2.5-0.5B comparison: even after the prescribed cost adjustment and rescoring on the 64K finalist block, its KL was 0.356045 versus 0.347997 for the original move, at 394,928,128 versus 395,128,832 counted MACs. This is evidence for the retained default in that experiment, not proof of superiority across seeds and targets, nor a held-out test comparison (`docs/audit/methodology/p_cross_ab200_results_2026-12-18.md`, §§4–5).

## Rank matching and pairing residuals

Each compressed rung factors only Q/O or gate/up/down as applicable. A shared rank $r$ gives costs $2hkd+4hr$ and $3(h+I)r$, respectively. Exact attention matching sets $r=(q-j)d/2$, which is integral for both head dimensions and requires the square Q/O geometry checked at build entry. The MLP rank is the nearest legal integer to $h(I-u)/(h+I)$; the minimum rank of 8 does not bind on these ladders. With nearest-integer rounding and no clipping, the absolute MLP cost discrepancy cannot exceed half a rank step, $3(h+I)/2$.

TBL Table 3.C.3. MLP rung coordinates and signed SVD-minus-OBS counted MACs.
| Rung | 0.5B removed | 0.5B rank | 0.5B residual | 1.5B removed | 1.5B rank | 1.5B residual |
|---|---|---|---|---|---|---|
| 1 | 480 | 682 | +768 | 896 | 1,180 | −3,072 |
| 2 | 960 | 607 | −4,992 | 1,792 | 1,049 | +768 |
| 3 | 1,440 | 533 | +6,528 | 2,688 | 918 | +4,608 |
| 4 | 1,920 | 458 | +768 | 3,584 | 787 | +8,448 |
| 5 | 2,400 | 383 | −4,992 | 4,480 | 656 | +12,288 |
| 6 | 2,880 | 309 | +6,528 | 5,376 | 524 | −15,360 |
| 7 | 3,360 | 234 | +768 | 6,272 | 393 | −11,520 |

For example, the 0.5B MLP rung 3 costs $3(896)(4{,}864-1{,}440)=9{,}203{,}712$ with OBS and $3(896+4{,}864)(533)=9{,}210{,}240$ with SVD. The maximum realized discrepancy over all MLP rungs is 0.04993% of a dense MLP block at 0.5B and 0.03720% at 1.5B; the rounding bounds are 0.0661% and 0.0381%. The separate 0.1%-of-dense-block switch guard is checked on the actual pair costs and excludes no rung for either geometry. The builder writes both operator entries and records the pairing in the switch table; the switch guard is not a build-time filter that suppresses an SVD rung. A per-block residual of 0.05% must not be confused with a whole-model comparison margin of 0.05 percentage points.

## Storage, reachable allocations and comparison matching

The payload estimate uses two bytes per stored weight or factor coefficient. Per MLP OBS snapshot with $m$ retained channels it counts $6hm+4m$ bytes (three matrices and the channel index vector). Per OBS attention snapshot with $t$ retained query heads it counts $4htd+2td+4t$ bytes (Q/O, query bias and head indices). Each SVD matrix stores only its maximum-rank factor pair; lower ranks slice it. For the MLP the factor total per block is $6(h+I)r_{\max}$ bytes, and for attention it is $8hr_{\max}$ bytes. File headers and descriptive metadata are not included in these tensor-payload formulas. There is no copy of the dense rung or fixed matrices.

TBL Table 3.C.4. Predicted tensor payload by category (decimal GB).
| Model | OBS MLP | OBS attention | SVD factors | Total |
|---|---|---|---|---|
| 0.5B | 2.661 | 0.496 | 0.637 | 3.794 |
| 1.5B | 9.715 | 1.432 | 2.323 | 13.470 |

A roughly 5% MLP step offered finer allocation control but increased estimated storage to 6.32 and approximately 24.00 GB in the granularity audit, with 13 and 14 non-dense MLP rungs, respectively. Conversely, the audited 15% alternative saved storage but widened a one-block move to about 0.401 whole-model percentage points, leaving little room within the 0.5-point band. These calculations explain the selected compromise; they neither establish optimality nor imply that every coarser step would exceed the band. The current predicted payloads are from the v4 manifests, not the earlier granularity audit’s preliminary size for the 1.5B attention floor.

The all-OBS deepest configuration gives approximately 50.57% and 59.56% whole-model reduction under the registered ladders. These are the design-envelope values reported by `Config.max_whole_reduction`; choosing the cheaper entry where nearest-rank rounding makes SVD slightly cheaper gives the hybrid maxima of 50.5688% and 59.5802%, respectively. A ceiling below this envelope is not on its own a representability proof. To check the discrete space, start each type’s attainable-total set at zero and add one legal cost per layer, deduplicating sums after each layer; combine the two totals, add $F$ and retain sums in the feasible band. This calculation enumerates attainable costs, not allocation frequencies or the region visited by mutation. At 0.5B the MLP contains 87.69% of searchable dense MACs; its larger step coexists with more scope for absolute savings. The 40% target was excluded under C69 to protect allocation freedom, not because it was unreachable. For example, even with all 24 attention blocks at their deepest rung, a 40% target still requires roughly 76% of the aggregate 0.5B OBS MLP rung depth; with attention left dense the requirement rises to about 91%. Neither condition implies that attention is mathematically pinned at its floor.

TBL Table 3.C.5. Feasible attention share of remaining searchable MACs; these are cost-space extrema for the hybrid ladder.
| Model | Dense share | At 10% target | At 20% target | At 30% target |
|---|---|---|---|---|
| 0.5B | 12.31% | 3.57–14.39% | 4.25–17.13% | 5.27–21.17% |
| 1.5B | 11.76% | 3.81–13.41% | 4.41–15.47% | 5.21–18.36% |

The 0.5B enumeration used 289 distinct attention totals and 64,440 distinct MLP totals; applying the same recurrence to the 1.5B ladder yields 281 and 95,609 totals, respectively. In the 0.5B hybrid cost space the nearest costs below the ceilings miss by 102, 76 and 51 MACs at the three targets; the analogous misses are 307, 614 and 153 MACs at 1.5B. Such small residuals confirm existence in the whole space, not attainability by the bounded, arm-specific matcher from every returned chromosome.

For comparison under Section 3.4.3, each arm must be inside a tighter margin against the common ceiling, $\operatorname{round}(0.0005M)$: 246,981 MACs at 0.5B and 771,785 at 1.5B. These are larger than one legal head-step cost; the 0.5-point feasibility-band width spans about 21.54 and 19.63 head steps, respectively. If enough legal upward-cost head steps are available, consecutive steps cannot jump completely over the comparison interval and 24 moves cover that scale of correction. Availability, arm restrictions and the bounded greedy path prevent this reasoning from becoming a universal guarantee. The fitness-blind equalizer makes legal single-block rung adjustments toward the anchor, preserves the arm and the feasibility band, avoids revisiting states, and stops on entering the margin, exhausting eligible moves, or reaching 24 moves. Adjusted models require new evaluation; an unmatched pair cannot support an equal-budget claim. The 0.5-point band is a design width with operational support, not a unique mathematical choice. In a mixed-build audit census only 4 of 24 stored runs already fell in the comparison margin, so the band cannot serve as a proxy for it. The single-seed cost-slope probes priced the full band at about 0.011–0.020 nats across targets and the tighter margin at about 0.0011–0.0020 nats; these are local empirical sensitivities rather than guaranteed bounds or significance thresholds (Appendix 3.G).

Evidence: `src/evohybrid/contract.py`, `config.py`, `database.py` (`predict_storage`, `_switch_table`) and `matching.py`; `configs/qwen05_probe.json` and `configs/qwen15_probe.json`; `docs/audit/methodology/ladder_granularity_audit_2026-12-11.md`, §1.2; `docs/audit/probes/out/probe_reachable_split_v4.json` (0.5B v4, build `1c7c0d02…`); `docs/audit/probes/out/probe_ch3_cost_matching_audit.json` (paired costs in both geometries, used also for the 1.5B recurrence); `docs/audit/chapter3/obs_svd_cost_matching_audit_2026-12-16.md`; decisions M09, M11, M13, C61–C69 and B08. Legacy probe 23 predates the adopted seven-rung MLP ladder and is not the current ladder authority.

# Appendix 3.D — Candidate Database Verification

## Artifact and reconstruction checks

This appendix supports Section 3.2.7. A candidate is resolved by its block, operator and rung. The manifest records format version, model and geometry, effective build configuration, split information, and the actual MACs for the candidate entries. Pruning entries reference compensated snapshots and retained indices; attention also records the retained heads’ original query-to-KV mapping. A factorized candidate references the two stored factors and selects the leading rank dimensions. The loader accepts the supported format (3), verifies compatibility with the effective build and checkpoint geometry, and resolves dense rung zero to the checkpoint rather than to a payload copy. Block tensor files and manifest writes are individually atomic; the build configuration and artifact provenance identify the source of the reconstructed candidate. A format identifier alone is not a compatibility certificate.

The operator uses $S$ lower triangular, with $H_d=SS^\top$. The SVD factor $B$ satisfies $BS=V_r^\top$ and the stored factor $A$ is $U_r\Sigma_r$. Unwhitening therefore uses a right triangular solve (`solve_triangular` with `left=False`), not the left product $S^{-1}V_r^\top$. This distinction matters even for square weights. Decompositions and OBS compensation use float64; executable payloads are cast to bfloat16. The exact arithmetic identities below validate the construction, not bitwise equivalence of factorized or pruned models with the dense checkpoint after casting.

TBL Table 3.D.1. Verification checks and corresponding repository tests.
| Check | Reference and criterion | Test file under `tests/` |
|---|---|---|
| OBS compensation and snapshot integrity | Compare the update with a weighted least-squares refit of the retained columns; verify that a shallow snapshot is not reconstructed by slicing a later compensated snapshot. | `test_obs_svd_math.py` |
| Whitened SVD | Verify that squared reconstruction error in the damped whitened metric equals the squared norm of the discarded singular values; check exactness at full rank within numerical tolerance. | `test_obs_svd_math.py` |
| Coupled MLP removal | Compare reduced gate/up computations with a reference that zeroes the corresponding intermediate contributions to down. | `test_obs_svd_math.py` |
| Covariance routing | Distinguish same-width attention and MLP inputs with different covariances; verify the MLP input hook at the post-attention normalization output and reject a missing input space. | `test_covariance_space.py` |
| Executable attention | Check exact dense logit round trip on the test fixture; compare physically removed uneven head groups to dense-width Qwen2 with the corresponding O columns zeroed. Check original KV mapping, projection and bias shapes, counted MACs and token-by-token cached execution against full forward. | `test_attention_d1.py` |
| Artifact integrity | Inspect manifest and entries, reconstruct block payloads, recompute costs from executable weight/factor dimensions, verify switch pairing, and check written size against the prediction (within 10%). The filename is historical; the current test uses the format-3 artifact. | `test_database_v2.py`, `test_contract_accounting.py` |
| Executed reconstruction diagnostic | Compare a stored relative block-output error with a fresh forward, check rung behavior on the test artifact, and verify that neither the entry schema nor operator placement uses an analytic proxy. | `test_block_error_proxy.py` |

The pruned attention adapter reuses the relevant Qwen2 rotary, attention and cache primitives and explicitly gathers K/V by original head identity. Standard dense-group replication alone would not preserve the mapping for uneven retained groups. The reference test disables the same output columns without physically changing the projection shapes. The archived D1 investigation found maximum block-output differences of $6.1\times10^{-5}$ over the reported bfloat16 rounding probes and at least $4.9\times10^{-2}$ for the tested structural defects; float64 equivalence held to approximately $8.8\times10^{-16}$. The seeded block test uses an absolute tolerance of $10^{-3}$ and a separate final-logit check. Downstream logits can amplify bfloat16 differences, so the dense bitwise check and the tolerance-bound pruned checks are deliberately distinct. These tests verify the adapted path on the reference setup, not numerical identity across arbitrary attention backends or GPUs.

## Build evidence and interpretation

TBL Table 3.D.2. Rebuilt database records (decimal GB; build fingerprints abbreviated).
| Artifact | Format / blocks | Build fingerprint | Predicted / written tensor payload | Stored pairing |
|---|---|---|---|---|
| `qwen05_probe_v4` | 3 / 48 | `1c7c0d02…` | 3.794 / 3.794 GB | Exact attention; maximum MLP residual 6,528 MACs |
| `qwen15_probe_v4` | 3 / 56 | `a7e8ad76…` | 13.470 / 13.470 GB | Exact attention; maximum MLP residual 15,360 MACs |

The artifacts are under `outputs/databases/`. Both manifests record builds from dirty worktrees; the base commits (`c0849df…` and `efe6fdc…`) are not by themselves exact descriptions of the build sources. The relevant manifest records, configuration fingerprint and worktree provenance should accompany any reuse. Format-2 records inform historical pilots but cannot stand in for the rebuilt databases. The targeted verification suite covering Table 3.D.1 was run against the main-repository implementation (`edcb024`) with real-checkpoint checks enabled (`EVOHYBRID_SLOW=1`): 52 tests passed. With the slow gates disabled, the same selection returned 36 passes and 16 skips. The real-checkpoint tests used their reference fixtures, including the 0.5B database; the existence of the 1.5B artifact is not evidence that all D1 numerical probes were repeated at that scale. Neither test count is a completed thesis comparison.

The separate `block_errors.json` measures the relative output difference between the candidate and dense block on the first 16 covariance windows (8,192 input tokens) using common captured dense inputs, rather than a matrix residual in the same metric used to construct the candidate. The 0.5B v4 build recorded 912 non-dense candidates (24 attention blocks with two operators at 12 rungs and 24 MLP blocks with two operators at seven rungs). The remediation record reports that fresh forward checks reproduced the saved values to within 5% on four blocks. This is an in-sample check of executed block behavior. It is not a fitness proxy, operator prior, baseline-selection signal or validation on held-out data; end-to-end comparisons use the separate test measurements under Section 3.4.

Evidence: `src/evohybrid/database.py` (`build_database`, `HybridDatabase`, `measure_block_errors`, `whitened_svd_factors`); `src/evohybrid/adapters/qwen.py` (`SearchedAttention`, covariance hooks and compressor); `docs/audit/codebase/d1_tolerance_investigation_2026-12-12.md` and the `probe_d1_*` scripts it identifies; `docs/audit/codebase/remediation_report.md`, §§6.1–6.2; v4 manifests and the test files identified in Table 3.D.1. Runtime and cross-device verification are treated separately in Appendix 3.E.
