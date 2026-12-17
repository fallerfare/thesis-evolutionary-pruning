# Recommended statistical analysis for EvoHybrid-SLM

**16 December 2026 · Proposed analysis plan for review**

**If two compressed models use nearly the same amount of computation, which one behaves more like the original Qwen2.5-0.5B?** Imagine that hybrid search gives the better average score, but pruning alone does better in one of three runs. Can we still say that hybrid consistently did better?

[Section 5 walks through that example](#5-decide-what-the-evidence-supports) using a table of six comparisons. [Section 6 explains what else we learn](#6-supporting-outcomes-and-allocation-analysis), including why a closer match to the original model can still mean worse predictions on real text.

The proposed rule describes the models we actually found on this benchmark. In [one simulation](STATISTICAL_SOURCE_AUDIT.md#d7--full-decision-under-synthetic-shared-errors), it incorrectly declared an advantage in 7.30% of trials. **We cannot promise that the risk of a false win stays below 2.5%.** A claim with that guarantee would need a revised method, review and validation on independent simulations. We can still report all the measured comparisons.

## 1. What questions will the experiment answer?

The study asks three questions. We specify what counts as evidence for each before seeing the final scores, so that the best-looking result cannot change the question afterward.

**RQ1. How well does each model preserve the original predictions?** At 10%, 20% and 30% reductions in whole-model counted multiply–accumulate operations (MACs), compare hybrid with all six alternatives below. The proposed main claim requires lower held-out KL divergence against both the fixed rule and pruning-only search across all three seeds, subject to the checks in section 5. The other comparisons provide context. Report their paired intervals without declaring additional wins.

**RQ2. Where did the search use each operator?** Each run yields a compression plan, called an allocation, for 48 blocks. Section 6 compares the plans across seeds and against the fixed rule. A plan dominated by pruning or one that leaves the attention share unchanged still answers this question. Keep the original plan separate from any later adjustment to match cost.

**RQ3. What did search achieve within its budget?** Use the pruning-only result from RQ1 once. Compare it with the SVD-only and random search results, and explain how the scores changed with the work spent finding a model. A better score on the text used to guide search still needs checking on held-out text.

### Where the 45 results come from

| Method | What it does | Models per budget |
|---|---|---:|
| Hybrid (`hybrid`) | Searches for an operator and a compression level per block | 3 |
| Pruning only (`prune`) | Searches levels using OBS structured pruning | 3 |
| SVD only (`svd`) | Searches levels using low-rank factorization | 3 |
| Random (`random`) | Samples feasible hybrid plans | 3 |
| Fixed rule (`fixed_rule`) | Uses SVD for attention and pruning for MLPs | 1 |
| Uniform pruning (`uniform_prune`) | Applies a uniform allocation with pruning | 1 |
| Uniform SVD (`uniform_svd`) | Applies a uniform allocation with SVD | 1 |

The four searches each use seeds 0, 1 and 2. The other three methods each produce one plan. That gives 15 compressed models per budget and 45 across the three budgets. The original dense model supplies the reference predictions. Report test KL and perplexity, parameter counts, checkpoint size where measured, and the actual reductions for both the whole model and the searched blocks.

The grid excludes `fixed_operator` and the 1.5B scale check. If separately authorized, a one-seed 1.5B check would be descriptive only. A 20% whole-model reduction requires a 23.56% reduction in the searched blocks on 1.5B and 27.61% on 0.5B. [L1–L2]

<details>
<summary>Which decisions still need review before adopting this plan?</summary>

The proposal follows Chapter 1 and section 3.6.5 where Table 3.8 differs. Reviewers still need to resolve that discrepancy and confirm that the main claim concerns both comparison methods together at each budget. The proposed additions cover how to pair seeds, center the statistical test, apply the one-sided 0.025 cutoff across all three budgets, handle missing results and report sensitivity. The existing requirements for consistency across seeds and minimum effect size stay in place.

Archive the approved version and date, prior pilot uses of test data, file hashes, software versions, random generators, numerical tolerances and any departures from the plan. The [methodology audit](STATISTICAL_METHODOLOGY_AUDIT.md) discusses alternatives. The [source ledger](STATISTICAL_SOURCE_AUDIT.md) explains the evidence labels and calculations D1–D7. This proposal leaves the manuscript, database, optimizer, budgets, comparison methods and data splits unchanged.

</details>

## 2. How do we make the comparison fair?

Two models in the project's [saved trial run](docs/audit/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json) both carried the label “20% compression.” The hybrid model actually reduced computation by **20.4608%**, while the uniform pruning model reduced it by **20.2519%**. That left the pruning model with just over a million more multiply–accumulate operations (MACs) to spend on every token.

Suppose the pruning model had predicted the test text better. How much credit should we give pruning, and how much should we give the extra computation it kept? The scores alone couldn't tell us. That is the problem **budget matching** tries to reduce. We bring both models close to the same cost before comparing their predictions.

### Why did the search allow different costs in the first place?

The search can remove a whole attention head or a group of MLP channels. It can't remove half a head to hit a particular number. If we required every candidate to save exactly 20.0000%, we could exclude useful combinations simply because their parts don't add up to that exact amount.

For that reason, the study uses two ranges. During search, the **feasibility band** admits models that save roughly 20.00% to 20.50% of the original model's counted MACs. For the final comparison, the **matching margin** narrows that range to roughly 20.00% to 20.05%. The lower limit stays at 20% because every model must deliver at least the promised saving. The upper limit moves closer to 20% to reduce how much extra work one model can do compared with another.

We check each model against the same target. Even if two models both saved exactly 20.40%, they would agree with each other but still fall outside the range the study chose for its 20% comparison. Conversely, a model that already saves 20.03% qualifies without any changes. Once the model qualifies, we can evaluate the plan the search actually found.

### Why did the pruning model need nine adjustments?

Let's follow the uniform pruning model from the trial. The original Qwen2.5-0.5B uses 493,961,216 counted MACs per token. Saving at least 20% leaves room for at most **395,168,972 MACs**. The pruning model used 393,924,608, so it could afford another 1,244,364 MACs without breaking the budget.

That explains why the next step may seem backwards. **To make the comparison fairer, the planner gives this model some computation back.** It can do that by selecting a less compressed version of a block from the database. We call each available compression level a *rung*. For attention pruning, moving from rung 4 to rung 3 means removing three heads instead of four.

The planner had two natural ways to spend the unused budget. Restoring one group of 480 MLP channels would add 1,290,240 MACs. That would put the model **45,876 MACs over the limit**, so the planner ruled it out. Restoring one attention head would add only 114,688 MACs. That smaller step would keep the model within budget and bring it closer to the target.

Restoring a head cost exactly the same in all 24 attention blocks. With no cost advantage to distinguish them, the planner chose the first block in the database, `L00.attention`. The next time it faced the same tie, it chose that block again. This is why the first four moves restored all four missing heads in layer 0 before the planner moved on to layer 1. **The order tells us how the planner broke a tie. It tells us nothing about which layer mattered most for prediction.**

| Point in the saved plan | Counted MACs per token | Unused MACs below the ceiling | Whole-model reduction |
|---|---:|---:|---:|
| Original uniform pruning model | 393,924,608 | 1,244,364 | 20.2519% |
| After restoring one head in layer 0 | 394,039,296 | 1,129,676 | 20.2287% |
| After restoring all four in layer 0 | 394,383,360 | 785,612 | 20.1590% |
| After restoring four more in layer 1 | 394,842,112 | 326,860 | 20.0662% |
| After restoring one in layer 2 | 394,956,800 | 212,172 | **20.0430%** |

After eight moves, the model still saved slightly more than 20.05%. The ninth brought it inside the agreed range, so matching stopped there. A tenth head would have brought the cost even closer to the ceiling, but the study's stopping rule preserves the first plan that qualifies. The 24-move limit matters only if the planner needs to keep looking for a match.

The hybrid model took a different route. It had more room under the ceiling, so it could afford to relax compression in an MLP block first. Seven smaller attention adjustments followed. It finished at **20.0359%**. The two models started 1,031,808 MACs apart and finished just **34,816 MACs apart**. That is what matching achieved in this trial. We still need to measure the new models to find out which predicts better.

### Why keep prediction scores out of these decisions?

Think back to the first move, when restoring a head in any of 24 layers would have cost the same. We could have evaluated all 24 alternatives and kept whichever produced the lowest KL divergence. Doing so would give the uniform pruning baseline an extra round of optimization, even though its purpose is to show what a simple allocation achieves without a search. If we used the held-out test text to choose the layer, the final score would also reflect a choice made using the answers we planned to evaluate on.

That is what **fitness-blind matching** means here. The original evolutionary search uses prediction quality on its fitness text to choose a model. Once that search ends, the matching procedure uses the available compression levels, the method's restrictions and the resulting costs to decide what to change. Neither fitness scores nor test scores get a vote, even when several choices cost exactly the same. [How the planner selects a move](src/evohybrid/matching.py#L92).

### Why check every move if the final model looks right?

The first four adjustments in the example took an attention block all the way to rung 0. At that point the block is **dense**, meaning it has its original weights and no compression method assigned to it. That detail matters if a later move compresses the block again.

Consider a block already compressed with pruning. Moving it from rung 3 to rung 2 keeps pruning in place. The planner cannot switch directly to SVD. If the block returns to dense first, the planner must decide which method to use when it leaves rung 0. Hybrid may choose either. A pruning-only model must return to pruning, an SVD-only model must return to SVD, and the fixed rule must use SVD for attention and pruning for MLPs.

The [current command-line planner](src/evohybrid/matching.py#L282) uses the hybrid set of options when it processes every method. We can see the consequence in the ninth move of the saved trial. Replaying the first eight moves left three dense blocks. The hybrid planner considered **72** possible next moves, including an SVD option on each of those three blocks. Uniform pruning permitted only **69**.

In this instance, removing the three extra options left the winning move unchanged. Both versions restored a head in layer 2. The saved model therefore passed this check. The point of replaying the choices is that the final list of blocks cannot tell us what alternatives the planner considered, whether one affected a tie, or whether an earlier step temporarily violated the method's rules. [Source ledger, L6 and L12](STATISTICAL_SOURCE_AUDIT.md).

### What happens if the planner cannot get close enough?

At each step the planner looks one move ahead and chooses the eligible result closest to the ceiling. It remembers every complete plan it has visited so it cannot spend its allowance undoing and repeating the same changes. It stops if it runs out of new legal moves or reaches 24 adjustments.

Because it follows just one sequence, it can miss a route that a different first choice would have opened up. If the model is still outside the margin, the accurate description is **“unmatched by the prescribed procedure.”** That tells the reader what failed without claiming that every possible route would have failed.

We can still show what the model cost and how well it performed at that cost. What we cannot do is invent a score at 20% by drawing a straight line between two measured results. The two endpoints might remove different heads or use different operators, and the line between them need not describe any model we could actually run. If a required comparison stays unmatched, the joint claim in section 5 remains unresolved for that budget.

### Which model do we evaluate after matching?

The label “uniform pruning” describes how the original model was built. After matching, layers 0 and 1 in this example have all their attention heads back, while other layers still have heads removed. The adjusted model therefore has a different plan, and its predictions may have changed. Pairing its new cost with the original model's KL would give the reader a result that no single model achieved.

We keep both plans so readers can see what matching changed. For the comparison we evaluate the adjusted model again on exactly the same held-out passages as its competitors. For the analysis of what the search chose, we start with the original plan and report the adjustments separately. This distinction keeps the planner's preference for the lowest block index from looking like a discovery about early layers.

<details>
<summary>How to reproduce the cost calculation and verify the saved records</summary>

#### Establish which run produced each model

The individual result files from [the experiment runner](src/evohybrid/experiments.py#L128) contain the block choices and, with `--test-finalists`, the test measurements. The summary alone cannot establish that the same model produced both. A complete result has `status == "done"` and identifies the model revision, code revision, database (`build_hash`), search (`search_hash`), evaluation (`eval_hash`), stage schedule and data splits. The ordered test indices and checksum should agree with the database metadata.

If several files describe the same method, budget and seed, their provenance and rerun history determine which record belongs in the analysis. Settle that before reading their scores and keep failures and reruns visible. When only the test measurement is missing, evaluate the exact saved plan so that its replacement cannot be chosen for having a better test score. [L3, L12]

#### Reconstruct the cost from the selected blocks

For Qwen2.5-0.5B, the original model costs $M=493{,}961{,}216$ counted MACs per token. The output projection, `lm_head`, contributes $L=136{,}134{,}656$ of those MACs and stays unchanged. For a target fraction $R$, the ceiling is $A=\lfloor(1-R)M\rfloor$. Adding the actual cost of each selected block to the fixed projection gives $C=L+\sum_j M_j$. Looking up `best.per_block` in the database manifest lets us verify `best.whole_model_cost` independently.

The whole-model reduction is $100(1-C/M)$. The reduction in the blocks we can change is $100[1-(C-L)/(M-L)]$. The latter percentage is larger because those blocks must supply all the savings while the output projection stays intact.

The intended search band is $A-0.005M\le C\le A$. The tighter comparison requires $0\le A-C\le0.0005M$. Once we know $C\le A$, the integer check $2000(A-C)\le M$ avoids relying on rounded percentages. For this model, the exact allowance is 246,980.608 MACs, so the largest whole number that fits is 246,980. The [implementation](src/evohybrid/matching.py#L57) rounds to 246,981 and [rounds the bottom of the search band down](src/evohybrid/contract.py). Record any boundary discrepancy explicitly. The cost ceiling still applies even if an absolute-distance check passes. [L6, L14]

#### Replay the planner's decisions

Each replay starts with the original plan and the operators allowed for that method. A candidate changes one block by one rung in either direction. The database must contain that entry, the resulting model must remain in the search band and the complete combination of levels and operators must be new. Two plans can cost exactly the same while assigning different blocks, so checking for a repeat requires the full plan.

Among those candidates, the planner minimizes the absolute distance to the ceiling. Ties go to the lowest block index and then the smallest absolute change in rung. Every current move changes one rung, so the last comparison cannot distinguish two operators offered for the same dense block. If a tie remains, Python's `min` takes the first candidate in enumeration order. Reproducing the [allowed operator order](src/evohybrid/algorithm.py#L113) is therefore part of checking a tie. The replay should agree with each recorded move and stop at the first qualifying plan. [L6, L12]

The trial above uses the two entries in `plans` from [the archived matching file](docs/audit/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json). Its `adjustments` list records the chosen moves. The 72 and 69 counts come from reconstructing the alternatives with the 0.5B cost formulas before move nine, after excluding visited plans. The planner calculated the cost of these possibilities without running the models.

#### Connect the adjusted model to its test results

The source file, method, target and seed connect each `plans` entry to the run that produced it. For an adjusted model, replaying all of `adjustments` should reproduce `adjusted_chromosome` and its cost. The singular field `adjustment` contains only the first move. The final cost determines `adjusted_residual_pp` and `adjusted_margin_holds`, and the adjusted block map determines how much computation remains in attention and MLPs.

The [separate evaluation record](src/evohybrid/matching.py#L350) from `--reevaluate` links back through `source`. Its `realized_reduction` and `margin_holds` must agree with the adjusted plan before we use its `test` results. A pair's `claim_allowed` flag tells us only whether the planner accepted both costs. It cannot verify the moves, the test data or the statistical criteria in section 5. [L12–L13]

#### Check that the scores describe the same text

Each of the 146 test windows contains 2,048 tokens. The first supplies context, leaving 2,047 next-token predictions per window and 298,862 scored positions in total. This is why `test.window_kl` and `test.window_nll` should each contain 146 ordered means, with every `window_tokens` entry equal to 2,047, `context_len` equal to 2,048 and `n_tokens` equal to 298,862.

The mean window KL should reproduce `test.kl`, and exponentiating the mean window negative log-likelihood should reproduce `test.ppl`. A shuffled list of windows could still pass both checks while pairing the wrong passages. Check `window_dense_nll` in order across runs, compare `dense_ppl` and verify that restoring the dense model reproduces its original predictions. The rounded dense perplexity of 13.08 is a reference for this specific protocol. Any unexplained drift, nonfinite value or change in ordering needs investigation before pairing. [L7, D3]

</details>

### How do we pair the runs once their costs and test passages agree?

Suppose we are looking at hybrid seed 1. We compare it with seed 1 from each of the three other searches and with the one model from each of the three fixed plans. Matching seed numbers gives us a rule we can follow before seeing the scores. The searches may still make different random choices as they progress, even when they begin with the same seed.

That gives six comparisons per hybrid run, 18 per budget and 54 across all three budgets. Section 5 uses the two comparisons against the fixed rule and OBS-only for each hybrid run. Those account for six per budget and 18 overall.

The matching file also lists other seed combinations. We can use them to show a three-by-three table of all hybrid and OBS-only pairings. With three complete runs on each side, averaging all nine differences gives the same answer as averaging the three same-seed differences, because each model contributes equally either way. The individual signs can still change. Showing the full table makes that dependence visible without picking the most flattering pairing or treating nine comparisons of six models as nine independent runs. [E13, L12]

## 3. Why separate differences between passages from differences between runs?

Imagine that we have finished matching two models at the 20% budget. One came from hybrid search with seed 0. The other came from the fixed rule, which uses SVD for attention and pruning for the MLP. We give both models the same test text and ask **which one comes closer to the original Qwen model's predictions, and by how much?**

In the worked example below, hybrid scores 0.110 and the fixed rule scores 0.120. Their difference is −0.010. To understand what those numbers mean, it helps to start with one prediction and follow it through the calculation. All the scores in this example are hypothetical. They illustrate the first comparison in section 5.

### 3.1 What does it mean for one prediction to be closer?

Suppose the text so far reads “The forecast calls for …” and, just for this example, the only possible next tokens are “rain” and “snow.” Each model gives us a probability for each possibility.

| Model | Probability of “rain” | Probability of “snow” |
|---|---:|---:|
| Original, uncompressed Qwen | 80% | 20% |
| Hybrid | 70% | 30% |
| Fixed rule | 60% | 40% |

All three models would pick “rain” if we asked for their single most likely answer. That hides a difference we care about. The original model was four times as confident in “rain” as in “snow,” and compression weakened that preference. Hybrid preserved more of it.

**KL divergence** puts a number on how much the probability distribution changed. Let $P(v)$ be the probability the original model assigns to a possible next token $v$, and let $Q(v)$ be the probability a compressed model assigns to that same token. For one prediction, we calculate

$$
D_{\mathrm{KL}}(P\parallel Q)=\sum_v P(v)\ln\!\left(\frac{P(v)}{Q(v)}\right).
$$

Read the expression from the inside out. For “rain,” the ratio $0.80/0.70$ is greater than one because hybrid assigned less probability to rain than the original did. Its logarithm is positive. For “snow,” the ratio $0.20/0.30$ is less than one, so its logarithm is negative. If both models had assigned a token the same probability, its ratio would be one and its logarithm would be zero.

The factor $P(v)$ tells us how much weight to give each term. We want to measure how well compression preserves the original model's predictions, so the original model supplies those weights. Here “rain” receives a weight of 0.80 and “snow” receives 0.20. Reversing the models would change both the weights and the ratios, which is why the order matters.

For hybrid, the two contributions add up to

$$
0.80\ln(0.80/0.70)+0.20\ln(0.20/0.30)
\approx 0.106825-0.081093
\approx 0.02573.
$$

Using the fixed rule's probabilities in the same calculation gives

$$
0.80\ln(0.80/0.60)+0.20\ln(0.20/0.40)
\approx 0.09152.
$$

Individual contributions can be negative, but the full KL divergence is always at least zero in exact arithmetic. A KL of zero means the two distributions agree completely. Here **0.02573 is closer to zero than 0.09152**, so hybrid better preserved this particular prediction. We use natural logarithms, which give the result its unit, the *nat*.

We could reach that conclusion before seeing which word actually came next. If the next word happened to be “snow,” the fixed rule would have given that observed word more probability. This is how the same example can favor hybrid on KL and favor the fixed rule on prediction of the actual text. Section 6 returns to that distinction when it explains perplexity.

### 3.2 How does one prediction become a score for a passage?

The real evaluation repeats the calculation over the entire vocabulary at every scored position. A passage, called a *window*, contains 2,048 tokens. The first token gives the model context to predict the second. The first two tokens give it context to predict the third, and so on through the last token. That gives us 2,047 predictions whose next token lies inside the window.

We now have 2,047 KL values for each compressed model on this passage. Their mean is the window score $K$. Written with every index visible, the equation is

$$
K_{rasi}=\frac{1}{2047}\sum_{t=1}^{2047}
\underbrace{\sum_v P_{it}(v)\ln\!\left(\frac{P_{it}(v)}{Q_{rasit}(v)}\right)}_{\text{KL for one next-token prediction}}.
$$

The inner sum is the “rain” and “snow” calculation with the full vocabulary. The outer sum collects those results as we move through the passage. Dividing by 2,047 tells us how much the predictions changed **per scored position**. We do not divide by the vocabulary size because the probabilities in the inner sum already weight the possible tokens and add up to one.

The small letters tell us which model and which piece of text we are looking at.

| Symbol | What it identifies | In our example |
|---|---|---|
| $r$ | Whole-model compression budget | 20% |
| $a$ | Method that produced the compressed model | Hybrid or fixed rule |
| $s$ | Search seed used to identify the run | Seed 0 for hybrid |
| $i$ | Window in the ordered test text | Window 1 of 146 |
| $t$ | Prediction within that window | One of 2,047 positions |
| $v$ | A possible next token | “rain” in the simplified example |

The earlier shorthand $K_{asi}$ left out $r$ because we had already chosen a budget. Writing $K_{rasi}$ makes it explicit that the 20% model has its own scores. We never mix in scores from the 10% or 30% models. The original model stays the same throughout the study, so $P_{it}$ only needs to identify the passage and position.

The [evaluation code](src/evohybrid/evaluate.py#L71) already performs this calculation. Each number in `test.window_kl` is a window mean. If the first entry is 0.080, the division by 2,047 has already happened.

### 3.3 Why subtract the models' scores on each passage?

Some passages are harder for both compressed models to reproduce. If we compared hybrid on an easy passage with the fixed rule on a difficult one, we would have no way to tell how much of the difference came from the text. We avoid that problem by keeping each passage paired with itself.

Let $H$ stand for hybrid and $c$ stand for the method we are comparing it with. For each window $i$, the paired difference is

$$
d_{rcsi}=K_{rHsi}-K_{rcsi}.
$$

Here are the first four windows of a synthetic 146-window example. The final two rows summarize the remaining windows and the complete example. Each score is in nats per scored position.

| Test passage | Hybrid KL | Fixed-rule KL | Hybrid minus fixed rule |
|---|---:|---:|---:|
| Window 1 | 0.080 | 0.100 | −0.020 |
| Window 2 | 0.170 | 0.190 | −0.020 |
| Window 3 | 0.100 | 0.090 | +0.010 |
| Window 4 | 0.090 | 0.100 | −0.010 |
| Mean of windows 5–146 | 0.110 | 0.120 | −0.010 |
| **Mean of all 146 windows** | **0.110** | **0.120** | **−0.010** |

Look at windows 1 and 2. Both models' scores rise by 0.090 on the second passage, yet hybrid stays closer to the original by exactly 0.020 on both. Window 3 tells a different story. The fixed rule comes closer by 0.010, so the difference is positive. **A negative difference favors hybrid because we subtract the other model's score from hybrid's, and lower KL is better.** The negative sign belongs to the difference between the scores. Neither model has a negative KL.

The fixed rule produces just one model at this budget. When we move from hybrid seed 0 to hybrid seed 1, we keep the same 146 fixed-rule scores in the same order. Window 1 still contributes 0.100 on the fixed-rule side. Only the hybrid score can change. This is what it means to reuse the *deterministic comparator vector*. We have one measured list of scores that serves as the reference for three comparisons. When the other method also runs a search, such as OBS-only, we instead use its run with the matching seed.

### 3.4 What does the final difference tell us?

The symbol $\hat\Delta_{rcs}$, read as “delta hat,” stands for the mean difference we observed for one budget, one comparison method and one seed. The hat marks a value calculated from the passages we evaluated. The window index $i$ disappears because we have averaged over the windows.

$$
\hat\Delta_{rcs}=\frac{1}{146}\sum_{i=1}^{146}d_{rcsi}.
$$

In the table, the first four differences add up to −0.040. The other 142 windows contribute $142\times(-0.010)=-1.420$. Giving each window one vote produces

$$
\hat\Delta=\frac{-0.040-1.420}{146}=-0.010
\quad\text{nats per scored position}.
$$

Every window contains the same 2,047 predictions, so this gives exactly the same weight to each of the 298,862 positions. You can check the result by subtracting the two overall means, $0.110-0.120=-0.010$. We keep the individual paired differences because the overall means alone would hide the reversal on window 3 and leave us unable to examine how much the result depends on particular passages.

**Keep the sign when reporting the difference.** Taking the absolute value would make a 0.010 advantage and a 0.010 disadvantage look identical. The clearest way to report this example is “At the 20% budget, hybrid seed 0 had a mean test KL of 0.110 compared with 0.120 for the fixed rule, a difference of −0.010 nats per scored position.”

### 3.5 Where does the 8.33% come from?

The difference tells us how much KL changed in its original units. To give that number some scale, we can also ask what fraction of the fixed rule's divergence hybrid eliminated. The bar over $\bar K_c$ means the comparison model's mean KL over the same 146 windows. In this example, $\bar K_c=0.120$.

$$
\text{Relative reduction in KL}
=100\frac{\bar K_c-\bar K_H}{\bar K_c}
=-100\frac{\hat\Delta}{\bar K_c}
=-100\frac{-0.010}{0.120}
\approx 8.33\%.
$$

The sign changes because we are now describing a **reduction**. Hybrid had 0.010 less KL than the fixed rule, and 0.010 is 8.33% of 0.120. The 20% figure describes how much computation we removed from the original model. The 8.33% figure describes how much lower hybrid's divergence was than the fixed rule's at that budget. It says nothing by itself about accuracy or perplexity.

This percentage is optional because it can mislead when the comparison score is tiny. A drop from 0.000002 to 0.000001 is a 50% reduction, even though the two scores differ by only 0.000001 nat per position. When the denominator is close to zero, report the signed difference alone. For the dense model compared with itself, KL is exactly zero in theory, so a relative reduction would require division by zero.

### 3.6 How much does the answer depend on the passages?

Two comparisons can both average −0.010 for very different reasons. Hybrid might stay slightly ahead throughout the text, or it might do much better on a few passages and worse on many others. Keeping the 146 pairs lets us investigate that distinction.

**Correlation** describes whether the two models tend to depart from the original on the same passages. In our [synthetic example](#reproducing-the-example-in-section-3), the correlation between the two columns of window scores is about 0.766. Windows 1 and 2 illustrate the shared movement that contributes to a positive correlation. Correlation alone cannot tell us which model has lower KL. Adding the same constant to every hybrid score would shift the mean difference while leaving the correlation unchanged. If either column is constant, there is no variation in that column to correlate. Report the correlation as undefined, since a measured correlation of zero would mean something different.

The **paired standard error (SE)** describes how much the mean difference moves when we vary which stretches of text contribute to it. Section 4 explains how we draw 10,000 alternative sets of passages. Each time, we keep the two models on the same passages and recompute the mean difference. The standard deviation of those 10,000 means is the paired SE. For our synthetic example it is about **0.00115 nats per scored position**.

The **interval endpoints** give us two more useful numbers from those same 10,000 means. The 2.5th percentile is about −0.01236 and the 97.5th percentile is about −0.00779. In other words, the middle 95% of the resampled means fell between those values. Both ends are below zero, even though the fixed rule did better on 31 individual windows. The interval concerns the *average* difference, so individual passages can favor the other model.

We know the exact mean for this test file. Extending the interval to comparable text assumes that nearby passages may be related but that the underlying pattern remains broadly stable. If a change of topic or one unusually influential article makes that assumption doubtful, the interval describes sensitivity to the observed passages only. It cannot establish what would happen on a different corpus. [E1–E8]

### 3.7 What changes when we run the search again?

So far we have kept the compressed models fixed and varied the text. Now keep the test text fixed and change the hybrid search seed. In section 5's example the three hybrid runs have mean KL scores of 0.110, 0.112 and 0.114. Subtracting the same fixed-rule mean of 0.120 gives differences of **−0.010, −0.008 and −0.006**.

Those three differences average −0.008. Their sample standard deviation is 0.002, and the observed range runs from −0.010 to −0.006. That spread tells us how much the result varied among the three models the search actually produced. The paired SE of 0.00115 above answers a different question about the text evaluated with seed 0. A new search might choose a different compression plan, and rearranging passages cannot simulate that choice.

A useful results figure puts each seed's difference and interval on its own row, with a separate marker for the three-run mean and a bracket for the observed range. A line at zero marks a tie. A second line at the negative cost threshold from section 5 shows how large an average improvement the proposed rule requires. This lets the reader see both kinds of variation without combining them into a single uncertainty estimate.

<details>
<summary>How to summarize three runs without counting the same evidence twice</summary>

For each comparison, show the three differences, their mean, sample standard deviation, range, the count of favorable signs and the number of distinct compression plans. The sample variance divides the sum of squared deviations by two because we estimated the mean from three observations. Show the same descriptive spread for each searched method. A fixed method supplies one measured score, so there is no seed standard deviation to estimate for it.

The three searches all used the same test passages. Treating the 438 seed-window combinations as independent would count each passage three times. For the same reason, dividing one run's standard error by $\sqrt{3}$ would assume an independence we have not established. To explore the text sensitivity of the three-run mean, we can average the three differences within each window and resample those averages in shared stretches. The resulting interval still describes these three models.

Estimating how often a future search would succeed requires more evidence. Even in a simplified setting with three independent successes and a common success probability, the one-sided 95% exact lower bound would be only $0.05^{1/3}\approx0.368$. The shared test text makes that calculation an illustration of the limits of three observations. Resampling the three seeds or adding the observed text and seed variances together would require assumptions the study has not established. [E13–E15, E24, D4]

</details>

## 4. Could a few passages change the result?

Imagine that most of hybrid's advantage comes from one article. If we sampled that article less often, would the advantage disappear? We can explore this by building 10,000 alternative versions of the test set from the passages we already scored. This is called a **bootstrap**.

Neighboring windows may cover the same topic, so we draw ten consecutive windows at a time. When a stretch runs past the last window, we continue at the beginning. Each model gets the same selection in the same order. We then recompute each average difference. The middle 95% of those averages gives the interval used in section 5.

We repeat the calculation with stretches of five and twenty windows to see whether the conclusion depends on the choice of ten. A change in the conclusion belongs in the results. Ten remains the planned length in either case.

<details>
<summary>How to reproduce the draws and check whether the intervals are reliable</summary>

Stack all eligible paired vectors into a 146-row matrix. For each of 10,000 draws choose $\lceil146/b\rceil$ independent starts uniformly from 0 through 145. Append $b$ consecutive indices modulo 146 from each start, trim to 146 and apply the same indices to all columns, including NLL. Use NumPy PCG64 seed 365 as a proposed reproducibility choice, reset per length. For $b=10$, report the sample SD of the draw means and their linear 2.5% and 97.5% quantiles. These are marginal percentile intervals. No simultaneous or exact 95% coverage is claimed.

- For every contrast, show a trace, quarter-stream means, the paired ACF at consecutive lags 1–20 and the largest absolute shift in $\bar d$ after omitting one contiguous ten-window stretch. Keep all observations. Omission is an influence check.
- Repeat at five and twenty. Compute the nine-lag Bartlett SE given in the audit. Flag sign reversals, changes in interval exclusion, or changes in the joint decision under the alternate lengths. Report the primary result and the sensitivity together. Never promote a sensitivity to primary after inspection.
- D6 found 89.4% coverage at ten in one stationary null simulation. The simulation addresses nominal percentile intervals only. D7 found excess false wins for the complete rule in some null configurations. Holm does not correct a poorly calibrated elementary test. [E9–E12]

</details>

## 5. Decide what the evidence supports

**Can hybrid have the best average score and still fall short of the proposed criterion? Yes.** An average tells us how large the advantage was across three runs. The proposed rule also asks whether the advantage held in each run. One unusually good run can hide a loss in another.

### 5.1 What do the six comparisons tell us?

Imagine we reduce the whole-model counted MACs of Qwen2.5-0.5B by 20%. We want to know whether the compressed model still makes predictions like the original model. We measure the difference between their next-token probability distributions with **KL divergence**. Lower test KL means a closer match.

Hybrid can choose pruning or low-rank factorization (SVD) for each block. The **fixed rule** always assigns SVD to attention and pruning to the feed-forward blocks (MLPs). Beating that rule would show an advantage over assigning the operator by block type. **OBS-only search** can choose how much to prune in each block. Beating it would show an advantage over a search that can already vary compression across blocks using pruning alone.

Each seed starts the search with a different sequence of random choices. We run hybrid and OBS-only with three seeds. The fixed rule produces one model at this budget, so we reuse its score in every row.

**Worked example with hypothetical test scores.** Assume all models passed the cost and data checks in section 2. The numbers below illustrate the rule and are unrelated to any measured thesis result.

| Seed | Hybrid KL | Fixed-rule KL | OBS-only KL | Hybrid minus fixed rule | Hybrid minus OBS-only |
|---|---:|---:|---:|---:|---:|
| 0 | 0.110 | 0.120 | 0.116 | −0.010 | −0.006 |
| 1 | 0.112 | 0.120 | 0.117 | −0.008 | −0.005 |
| 2 | 0.114 | 0.120 | 0.113 | −0.006 | **+0.001** |

Read the last row first. Hybrid scored 0.114. That is closer to the original model than the fixed rule's 0.120, but OBS-only came closer still at 0.113. Subtracting the comparison score from hybrid's score makes **a negative difference favorable to hybrid**.

Hybrid averaged 0.112, compared with 0.120 for the fixed rule and about 0.1153 for OBS-only. It had the lowest average of these three methods and lower KL in five of the six comparisons. **The loss to OBS-only on seed 2 rules out the claim that hybrid beat both methods across all three seeds.** No statistical adjustment can change that observation.

Here is how to report the example.

> At the 20% budget, hybrid had lower test KL than the fixed rule in all three runs and lower test KL than OBS-only in two of three runs. The advantage over OBS-only depended on which run we compared.

### 5.2 What if hybrid has lower KL in all six comparisons?

Even six favorable scores leave three questions. The answers tell us how much weight to give the result.

**Could a few passages account for the advantage?** Suppose the seed 0 difference against OBS-only is −0.006, as above. We know exactly what happened on the test text. To see how much the result depends on particular passages, section 4 resamples stretches of that text, keeping the two models on the same passages each time.

An illustrative interval of −0.010 to −0.002 stays on hybrid's side of zero. An interval of −0.014 to +0.002 includes a tie and a possible reversal. The proposed rule requires the upper end of **every** 95% interval to fall below zero. Each interval describes how sensitive one comparison is to the text. It cannot tell us how a fourth search would turn out.

**Did we give ourselves three chances to find a favorable result?** Yes. We examine 10%, 20% and 30% reductions. Reporting only the strongest budget would hide the other two chances. The proposal therefore combines the six comparisons at each budget using the weakest statistical evidence, then applies Holm's adjustment across the three budgets. Section 5.4 shows the calculation.

**Did hybrid keep more computation?** Two models can both meet a 20% target while one retains slightly more computation. Heads and channels come in discrete sizes, so an exact match can be impossible. A model that keeps more computation might preserve the original predictions better for that reason alone.

The proposal uses earlier measurements on the search-fitness text to estimate how much KL might change across the allowed cost difference. At 20%, the estimate is about **0.00204 nats per scored position**. Hybrid's average KL improvement must exceed that amount against each method separately. The example clears this size threshold against both methods, by improvements of 0.008 and about 0.00333. It still fails the consistency requirement on seed 2.

This threshold addresses a specific concern about mismatched costs. It cannot tell us whether a reader would notice an improvement in generated text. Section 6 looks at what else the models did.

### 5.3 What can we write in the results chapter?

| What happened? | What can we conclude? |
|---|---|
| A required model is missing, invalid or outside the matching tolerance. | The comparison is incomplete. Identify the affected model and budget. |
| A seed ties or reverses the direction. | Report the tie or the runs that differed, as in the example. |
| Both comparison methods have lower KL in every run. | Report the observed direction and uncertainty. The plan only tests for a hybrid advantage. |
| Hybrid has lower KL in all six comparisons, but an interval touches or crosses zero. | The observed direction was consistent. For at least one comparison, the interval still includes a tie. |
| All six intervals fall below zero, but the adjusted test fails. | The individual intervals favor hybrid. The evidence falls short after accounting for all three budgets. |
| The statistical checks pass, but either mean improvement is at or below the cost threshold. | The estimated advantage is too small to clear the allowance for a cost mismatch. |
| All six comparisons are valid and favorable, all intervals fall below zero, the adjusted test passes and both averages clear the threshold. | These models met the proposed benchmark criterion at this budget. Report any sensitivity warnings alongside that conclusion. |

If all three budgets are complete and none passes, the study did not demonstrate a consistent advantage over both methods under this rule. That leaves open the possibility of smaller or less consistent differences. If a budget is incomplete, say which question remains unresolved.

**How strong is a passing result?** In [simulation D7](STATISTICAL_SOURCE_AUDIT.md#d7--full-decision-under-synthetic-shared-errors), hybrid had five real advantages and one true tie at each budget. The rule should withhold the joint claim because of the tie. In one setting it still declared a win at one or more budgets in 7.30% of simulated studies. The intended 2.5% limit therefore has no demonstrated guarantee here. A passing result describes these allocations on this benchmark. It cannot establish general superiority of either operator. [E22]

<details>
<summary>5.4 How to reproduce the statistical checks, including the Holm adjustment</summary>

**One seed against one method.** Let $\hat\Delta$ be the observed hybrid-minus-comparator difference and $\mu_{rcs}$ its expected value on comparable text for budget $r$, comparator $c$ and seed $s$, keeping both models fixed. The proposed test asks how surprising a difference this negative would be if the models were tied. Formally, it tests $\mu_{rcs}\ge 0$ against $\mu_{rcs}<0$ at the boundary $\mu=0$.

The resampled differences cluster around the observed difference. Subtracting $\hat\Delta$ from each draw mean $\hat\Delta_j^*$ moves that distribution to the tie at zero. Count how often this centered error reaches or falls below the observed difference. With $B=10{,}000$ draws, the approximate one-sided p-value is

$$
p_{rcs}=\frac{1+\sum_{j=1}^{B}\mathbf1\{\hat\Delta^*_{j}-\hat\Delta\le\hat\Delta\}}{B+1}.
$$

Adding one avoids a reported p-value of zero. The calculation approximates the errors under a tie by shifting the resampled distribution. Counting how many unshifted draws favor hybrid would answer a different question. Neither fraction gives the probability that hybrid is better.

The proposed one-sided cutoff of 0.025 matches the 2.5% in one tail of an equal-tailed 95% interval. The centered test and the percentile interval use different ends of the error distribution and can disagree when it is skewed. Keep both requirements and report any disagreement. [E9, D5]

**One budget.** The largest of the six p-values, $p_r=\max_{c,s}p_{rcs}$, determines whether all six meet a given cutoff. This is an intersection–union test. If even one required advantage is absent, the full claim can pass only if the test for that comparison passes in error. This logic allows dependence among the six comparisons, provided each test is valid. It gives no separate error guarantee for claims about individual comparisons.

If any required comparison fails validation or matching, report the budget as “not evaluable”. Use 1 internally to retain its place in the three-budget adjustment. That placeholder is never an observed p-value.

**All three budgets.** Sort the three budget p-values from smallest to largest. Holm's procedure compares them in that order with $0.025/3$, $0.025/2$ and $0.025$. Stop at the first failure. The remaining budgets also fail this step. This separate numerical example illustrates the adjustment alone. The p-values below do not come from the scores in section 5.1.

| Order tested | Budget | Largest of six p-values | Cutoff | Holm-adjusted p-value |
|---|---:|---:|---:|---:|
| First | 20% | 0.006 | 0.00833… | 0.018 |
| Second | 30% | 0.011 | 0.0125 | 0.022 |
| Third | 10% | 0.020 | 0.025 | 0.022 |

The last adjusted value stays at 0.022 because Holm keeps the largest adjusted value reached so far. In sorted order the formula is

$$
\tilde p_{(j)}=\min\left(1,\max_{k\le j}(4-k)p_{(k)}\right).
$$

Return each adjusted value to its budget and compare it with 0.025. Report the individual unadjusted intervals alongside these decisions. The same three-budget adjustment applies whether the conclusion names a budget or says “at least one budget”. Separate claims about individual comparators would require a wider set of tests approved before seeing the results. [E10–E11, D5]

</details>

<details>
<summary>5.5 How to check whether a cost difference could explain the result</summary>

There are two calculations because the **average** can clear the threshold while **one pair** remains sensitive to its exact cost.

For the average, the fitted slope $\hat\beta_r$ estimates the change in KL per percentage point of additional whole-model compression. Multiplying its magnitude by the 0.05 percentage point matching tolerance gives the threshold $F_r=0.05|\hat\beta_r|$. The [fitness measurements in D2](STATISTICAL_SOURCE_AUDIT.md#d2--fitness-slopes) give these values for this build.

| Whole-model reduction | Minimum improvement to exceed, in nats per scored position |
|---|---:|
| 10% | 0.0010962151 |
| 20% | 0.0020419333 |
| 30% | 0.0015762345 |

Use the unrounded values from the verified fitness files. For each comparator separately, require $\bar\Delta_{rc}=\sum_s\hat\Delta_{rcs}/3<-F_r$. Verify the file hashes before use. A change to the database or screening design calls for repeating the same fitness measurements and recording the new thresholds before the final runs. Deriving a threshold from test scores would let the outcome influence the rule.

For an individual pair, suppose hybrid compressed 0.03 percentage points less than its comparator at the 20% target. The fitted slope predicts that this difference alone could favor hybrid by about 0.001225 nats. If hybrid's observed difference were −0.001, removing that estimated contribution would give roughly +0.000225. The direction would reverse. Report the measured score and flag the comparison as sensitive to cost.

To reproduce this check, let $M$ be the dense cost, $A$ the target cap and $C_a$ the actual cost of model $a$. Its excess reduction is $e_a=100(A-C_a)/M$ percentage points. The exported `residual_pp` uses the opposite sign. For each seed report the following quantities side by side.

| Quantity | Meaning |
|---|---|
| $x_s=e_{Hs}-e_{cs}$ | How much more hybrid compressed, in percentage points |
| $g_s=\hat\beta_r x_s$ and $\lvert g_s\rvert$ | Estimated contribution of the cost difference to KL and its magnitude |
| $\hat\Delta_s$ | Measured KL difference |
| $\hat\Delta_s-g_s$ | What the difference would be under this estimate of the cost effect |

Flag a pair whenever $|g_s|\ge|\hat\Delta_s|$ or the scenario reverses the sign. Avoid attributing that pair's difference to the search method alone even if the three-seed mean clears the threshold. Repeat with zero and twice the fitted slope to show how the assumption affects the interpretation. These scenarios leave the threshold fixed and provide no confidence limits. [L6, D2]

</details>

## 6. Supporting outcomes and allocation analysis

The example in section 5 leaves an interesting result even though hybrid lost one comparison. It matched the original model more closely than the fixed rule in all three runs. **Did that help it predict the actual text? Which choices differed from the fixed rule? How much work did the search take?** Each question needs a different piece of evidence.

### 6.1 Did the model predict the actual text better?

KL measures agreement with the original model across all possible next tokens. **Perplexity (PPL)** measures how much probability the compressed model assigned to the tokens that actually appeared. Lower perplexity means it predicted the held-out text better on average.

Suppose the original model strongly expects “rain”, but the next word is “snow”. A compressed model that follows the original closely can still give “snow” very little probability. Another model could disagree with the original and assign more probability to “snow”. That is why KL and perplexity can move in opposite directions.

Return to seed 0. Hybrid had lower KL than OBS-only. If its hypothetical perplexity were 15.3 against 15.0 for OBS-only, the ratio would be 15.3 / 15.0 = 1.02. We would report that **hybrid matched the original predictions more closely, while its test perplexity was 2% higher**. The KL advantage alone would give us no basis to claim better prediction of the text.

**Calculation.** For each run, average the negative log-likelihood (NLL) across the same equally sized test windows used for KL. Then exponentiate once, $\mathrm{PPL}_a=\exp(\bar\ell_a)$, where $\ell_{ai}$ is the mean NLL in window $i$. Exponentiation is nonlinear, so averaging window perplexities would change the result.

The paired log difference is $d=\overline{\ell_H-\ell_C}$. The perplexity ratio is $\exp(d)$ and the percentage change is $100[\exp(d)-1]$. For an optional descriptive interval, use the shared draws from section 4 and exponentiate the paired log interval endpoints. Across three runs, label the arithmetic mean of the three PPLs separately from the geometric mean obtained by exponentiating their average NLL. [E20]

### 6.2 Did hybrid choose the same compression plan as the fixed rule?

Suppose the fixed rule uses SVD at level 2 for one attention block. Hybrid might use SVD at level 4. The two methods agree on **how** to compress that block and disagree on **how much** to compress it. If hybrid left the block dense, it chose to keep the block intact.

A map of all 48 blocks makes these distinctions visible. For every layer, show the attention and MLP choices for each of the three seeds. Record both the operator and its compression level, also called the rung. Count dense blocks separately so the OBS and SVD percentages have a clear denominator.

Compare the maps in three ways. First, did both plans leave the block dense or both compress it? When both compressed it, did they choose the same operator? If so, did they also choose the same rung? Show these agreements against the fixed rule and between seed pairs 0–1, 0–2 and 1–2. The blocks share a budget, so a choice in one block limits choices elsewhere. Treat the counts as descriptions of these models and avoid binomial tests that assume independent blocks.

**Where did the remaining computation go?** Divide the counted MACs retained in attention by the total retained in attention and MLP blocks,

$$
a=\frac{C_{\rm attn}}{C_{\rm attn}+C_{\rm MLP}}.
$$

For example, a rise from 12% to 14% means attention accounts for two percentage points more of the remaining block cost. At a fixed total cost, that shift means the search kept more computation in attention and less in MLPs. If the totals differ, check both absolute costs before saying which blocks lost computation.

Show the starting costs (`init_per_type`), final search costs (`per_type`) and change in percentage points (100 times `attention_share_shift`) for each original search. If cost matching changed a model afterward, show that extra change separately, along with the maps before and after matching, rung distributions and repair counts. Otherwise a reader could mistake a matching adjustment for a choice the search made. [L13, E17]

### 6.3 What did the search achieve within its time and evaluation budget?

A lower score during search tells us that the search found a model that better matched the original on the **fitness text**. The comparison in section 5 uses separate **test text** to see whether that advantage carried over. Choosing a generation by its test score would let the test text influence the search.

Plot the fitness history (`history`) by generation and use `stage_records` to label how much text each stage evaluated. A score can change when the evaluation sample grows, even if the model stays the same. For random search, show the best screening score so far and mark the single candidate evaluated at the larger stage separately.

Report the number of evaluations at each stage (`n_evals_per_stage`), distinct evaluations (`n_unique_evals`), accepted changes and stretches with no improvement. Include elapsed search time and peak memory. A flat stretch tells us how the search ended within its limit. It cannot predict what another hundred generations would achieve. Likewise, the time spent finding a model tells us nothing directly about how fast that model generates tokens. [L5, D3]

## 7. How does the code make the decision?

The NumPy code below connects the steps in sections 4 and 5. `paired_columns` resamples the passages and calculates one interval and p-value per comparison. `holm3` adjusts for the three budgets. `decide` checks the six comparisons at each budget and returns the result of each check alongside the overall decision.

<details>
<summary>Inputs, Python code and checks for borderline results</summary>

This example uses the proposed rule. It expects already validated records. It does not load a database, infer matched status or modify the runner. For the 18 required columns use budget order (10,20,30), then comparator order (fixed rule, OBS-only), then seed order (0,1,2). Compute available columns together. Restore absent slots as NaN in the summaries with `eligible=False` before calling `decide`. Pass unrounded D2 floors. A constant series receives a conservative no-test flag here. Report it separately as degenerate. Preserve bootstrap seed, length, draws, library version and raw tail counts.

```python
import numpy as np

def paired_columns(D, b=10, B=10_000, seed=365):
    # Aligned rows in stream order. One column per contrast.
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != 146 or not np.isfinite(D).all():
        raise ValueError("Expected 146 complete, aligned, finite rows")
    n, k = D.shape
    rng = np.random.default_rng(seed)
    mean = D.mean(axis=0)
    draws = np.empty((B, k))
    for j in range(0, B, 250):
        m = min(B-j, 250)
        starts = rng.integers(n, size=(m, (n+b-1)//b, 1))
        ix = ((starts + np.arange(b)) % n).reshape(m, -1)[:, :n]
        draws[j:j+m] = D[ix].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975], axis=0, method="linear")
    p = (1 + ((draws - mean) <= mean).sum(axis=0)) / (B + 1)
    p[np.ptp(D, axis=0) == 0] = 1.0
    return mean, draws.std(axis=0, ddof=1), lo, hi, p

def holm3(p):
    p = np.asarray(p, dtype=float)
    if p.shape != (3,) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Keep all three planned budget slots")
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * [3, 2, 1]))
    return out

def decide(mean, hi, p, eligible, floors):
    # Shape (budget, comparator, seed), in frozen order.
    mean, hi, p = [np.asarray(v, float).reshape(3, 2, 3) for v in (mean, hi, p)]
    ok = np.array(eligible, dtype=bool, copy=True).reshape(3, 2, 3)
    ok &= np.isfinite(mean) & np.isfinite(hi) & np.isfinite(p)
    raw = np.where(ok, p, 1.).max(axis=(1, 2))
    adj = holm3(raw)
    signs = (mean < 0).all(axis=2)
    intervals = (hi < 0).all(axis=2)
    floor = np.asarray(floors, float).reshape(3, 1)
    beyond = mean.mean(axis=2) < -floor
    complete = ok.all(axis=(1, 2))
    win = complete & (adj <= .025) & (signs & intervals & beyond).all(axis=1)
    return raw, adj, complete, signs, intervals, beyond, win
```

For Monte Carlo precision, at a probability near .00833 the estimated simulation SE with 10,000 draws is about .00091. Predeclare a numerical sensitivity pass with 100,000 draws for **all** columns if any ordered raw budget p-value is within two Monte Carlo SEs of its step cutoff. Retain the 10,000-draw decision and report instability. Doubling or increasing draws cannot add independent test material.

</details>

### Reproducing the example in section 3

The four displayed windows show how pairing works. To calculate a correlation and a resampling interval, we also need individual scores for the other 142 windows. The following code constructs those scores for teaching purposes. It uses no experimental results. Run it after defining `paired_columns` above.

Both models share some variation from one passage to another. The extra variation in the hybrid column lets the gap between them change too. Centering both sequences keeps the averages at the values in section 5. These choices deliberately produce the example's means, so the resulting interval is only an illustration of the arithmetic.

```python
import numpy as np

rng = np.random.default_rng(42)
shared, gap = rng.normal(size=(2, 142))
shared = 0.020 * (shared - shared.mean())
gap = 0.015 * (gap - gap.mean())
fixed = np.r_[0.100, 0.190, 0.090, 0.100, 0.120 + shared]
hybrid = np.r_[0.080, 0.170, 0.100, 0.090, 0.110 + shared + gap]
d = hybrid - fixed
mean, se, lo, hi, _ = paired_columns(d[:, None])

print("Mean KL for hybrid and fixed rule", hybrid.mean(), fixed.mean())
print("Difference in nats per position", mean[0])
print("Relative KL reduction (%)", -100 * mean[0] / fixed.mean())
print("Windows favoring the fixed rule", (d > 0).sum())
print("Correlation", np.corrcoef(hybrid, fixed)[0, 1])
print("Paired SE and interval endpoints", se[0], lo[0], hi[0])
```

## 8. How often does the rule miss an advantage or declare one by mistake?

A strict rule can miss real improvements. To learn how often that might happen, we can create artificial data where we know exactly which methods differ. We can then count how often the rule finds a real advantage and how often it declares one in error. Those rates depend on the scenario. They cannot tell us the probability that a particular thesis result is correct.

<details>
<summary>Which simulations have been run and how to repeat or extend them</summary>

The [audit](STATISTICAL_METHODOLOGY_AUDIT.md) gives the analytic sensitivity grid and explains why the quoted 14% requires independence. No final-grid minimum detectable difference can be estimated reliably from a different pilot pair. D7 completed four dependence settings with 2,000 trials each, including the full decision and a boundary null. The following procedure describes the design and possible extensions. With a fixed 146-window design, report scenario curves instead of retrospective “observed power”.

1. For a pre-grid stress check simulate 146 ordered rows for 18 contrasts. Use stationary Gaussian AR(1) columns at $\rho=0,.2,.5$ with innovations $\sqrt{q}Z_{\rm common}+\sqrt{1-q}Z_j$ for $q=0,.5,.9$. Start in stationarity and scale innovations by $\sqrt{1-\rho^2}$. These are scenarios, not fitted seed correlations. To target a finite-series mean SE $s$, multiply each unit-variance series by $sn/\sqrt{n+2\sum_{k=1}^{n-1}(n-k)\rho^k}$. Use D1's near-tie and method-level scales, plus mixed scales.
2. Shift means by 0, −1, −2, −3 and −4 SE. Include one null component with five strong alternatives per budget, all-null budgets, heterogeneous seed effects and a single favorable budget. Fix complete matching for initial power, then force one ineligible comparator to test handling. Replay the actual bootstrap, Holm and floor logic. Record coverage, false budget wins, probability of any false win, and probability of recovering each true joint win. Summarize 80% crossings only where reached. If adding seed variability, specify hypothetical seed SDs and hold each simulated offset fixed over windows. Label this a scenario for new searches.
3. Run on CPU in batches using shared block-count matrices, starting with 500 outer trials and reporting Monte Carlo SE $\sqrt{\hat p(1-\hat p)/N}$. Expand borderline cases as resources permit. Archive random seeds and settings. D6 and D7 document the completed checks. Mixed scales, a single favorable budget and extensions modeling search variability remain sensitivity options. Given D7, retain the benchmark rule as descriptive and seek review before claiming calibrated inference. No extra model searches are required.

</details>

### What to publish with the results

Release all 45 results, the dense check, matching ledger, paired tables, effect and spread summaries, cost diagnostics, allocation maps, histories, sensitivity results and software provenance. Verify the family includes all three budgets even when one fails. Keep search fitness, local diagnostics and any scale check out of the primary quality decision.
