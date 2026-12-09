# Preliminary Feasibility Study: Compression Ladder and MAC Budget Reachability

## 1. Background and Purpose

Now that we have finalized our MAC accounting convention, we need to conduct a preliminary feasibility study before proceeding with the full evolutionary search.

Our finalized MAC accounting convention is:

- **Include the LM head** in the whole-model MAC count.
    
- **Exclude embedding lookup** from the count.
    
- **Exclude attention-score operations**, specifically the (QK^\top) and attention-weighted value computations.
    
- Count **linear-projection MACs per processed token** as our reference metric.
    

The purpose of the feasibility study is to determine whether our proposed compression methods and their available compression levels can actually achieve the intended whole-model MAC reduction targets.

In simpler terms, we want to know whether our compression search space is sufficiently flexible and granular to support the experiments we are proposing.

We should establish this before investing significant time in evolutionary search runs.

## 2. What Are We Trying to Determine?

There are three main questions:

### A. MAC Budget Reachability

Can our candidate configurations achieve the proposed whole-model MAC reduction targets?

Our proposed targets are:

- 10% reduction
    
- 20% reduction
    
- 30% reduction
    
- 40% reduction, if feasible
    

We need to determine which targets are realistically achievable given the architectural constraints and the compression methods available to us.

### B. Compression Ladder Granularity

Are our available compression levels sufficiently fine-grained?

For example:

- Attention OBS removes whole query heads.
    
- MLP OBS removes groups of intermediate channels.
    
- Whitened SVD uses progressively lower matrix ranks.
    

If our compression steps are too large, we might jump from one side of a target MAC budget to the other without being able to reach a sufficiently close configuration.

If this happens, we may need to introduce finer compression increments.

### C. Comparison Fairness

Can our different experimental methods achieve comparable realized MAC reductions?

This is particularly important because we intend to compare:

1. OBS-only pruning.
    
2. Whitened-SVD-only compression.
    
3. Fixed operator assignment (SVD for attention, OBS for MLP).
    
4. Evolutionary hybrid selection.
    
5. Uniform allocation.
    
6. Random search.
    

We cannot simply assign every method the same nominal target and assume they achieved the same compression.

We need to compare their **actual realized whole-model MAC reductions**.

## 3. What Exactly Will We Do?

### Step 1: Construct the Proposed Compression Ladders

We will generate candidate compression levels for the 24 attention blocks and 24 MLP blocks of Qwen2.5-0.5B.

|Component|Compression method|Proposed compression unit|
|---|---|---|
|Attention|OBS structured pruning|Whole query heads|
|Attention|Whitened SVD|Progressively reduced matrix ranks|
|MLP|OBS structured pruning|Groups of intermediate channels|
|MLP|Whitened SVD|Progressively reduced matrix ranks|

These candidates should follow the structural constraints of the architecture.

### Step 2: Calculate the Actual MAC Cost of Each Candidate

For every candidate rung, record:

- Remaining dimensions and matrix ranks.
    
- Actual MACs after compression.
    
- MAC reduction relative to the original block.
    
- Contribution to whole-model MAC reduction.
    
- Whether the resulting configuration is structurally valid.
    

We should calculate actual MACs rather than relying on nominal compression percentages.

### Step 3: Test Combinations of Candidate Rungs

Individual block reductions do not automatically translate into the desired whole-model reduction.

We therefore need to examine combinations of compression choices across the 48 blocks.

We should determine:

- Which whole-model MAC reductions are achievable.
    
- How close we can get to each proposed target.
    
- Whether the same operating points are available across the comparison methods.
    
- Whether the candidate combinations satisfy the architectural and feasibility constraints.
    

An independent feasibility checker, such as dynamic programming or an integer optimization approach, may help us explore these combinations without having to run the full evolutionary algorithm.

### Step 4: Evaluate Whether the Ladder Needs Refinement

If the available compression levels are too coarse, we can refine them.

For example:

|Component|Possible refinement|
|---|---|
|MLP OBS|Reduce channel-group increments, e.g. 512 to 256 or 128 channels|
|Attention OBS|Retain head-aligned pruning, since partial-head pruning would violate the intended structure|
|Whitened SVD|Refine the rank/fraction grid beyond the existing 5% increments|

These are candidate adjustments, not decisions we should automatically adopt. We should first inspect the actual MAC distribution and achievable operating points.

## 4. Expected Outputs

At the end of the feasibility study, we should have:

1. **Candidate ladder inventory:** All available compression levels and their corresponding structural configurations.
    
2. **Realized MAC table:** Actual MAC costs and reductions for individual candidates and relevant combinations.
    
3. **Budget reachability report:** Which proposed whole-model MAC reduction targets are achievable.
    
4. **Operating-point comparison:** Whether OBS-only, SVD-only, fixed hybrid, and evolutionary hybrid can be compared at sufficiently similar realized MAC budgets.
    
5. **Ladder refinement recommendation:** Whether we need finer compression increments or adjustments to the candidate grid.
    
6. **Final experimental budget recommendation:** Which MAC targets we should carry into the main experiments.
    

## 5. Possible Outcomes and Worst-Case Scenario

The following are illustrative possibilities, not actual results.

|Target|Possible outcome|
|---|---|
|10%|Achievable|
|20%|Achievable|
|30%|Achievable, but difficult to match across methods|
|40%|Unachievable|

If this happens, we do not automatically force the 40% target into the experiments.

Instead, we should determine whether refining the ladder can make it feasible.

The worst-case scenario is that even after refining the candidate ladder, the different methods cannot reach sufficiently comparable MAC operating points.

If that happens, we may need to:

- Reduce the number of experimental MAC budgets.
    
- Select alternative achievable operating points.
    
- Restrict comparisons to budgets shared by all relevant methods.
    
- Explicitly document the limitations of the available compression space.
    

We must not change our finalized MAC accounting convention simply to make a target achievable.

## 6. What This Study Does NOT Determine

It is important to distinguish feasibility from the actual research experiments.

|Feasibility Study|Main Experiments|
|---|---|
|Can we achieve the MAC targets?|Which method produces better compression-quality trade-offs?|
|Are the compression rungs sufficiently granular?|Does evolutionary selection outperform fixed operator choices?|
|Can the methods be compared fairly?|Which method achieves lower KL divergence and perplexity?|
|Is the candidate search space practical?|Does our proposed approach demonstrate an advantage?|

The feasibility study does not attempt to establish that OBS, SVD, or evolutionary selection is better.

It only establishes that our experimental design is executable and that the comparisons can be conducted fairly.

## 7. Recommended Execution Order

1. Finalize and apply the MAC accounting convention. **(Already decided)**
    
2. Construct the proposed OBS and SVD compression ladders.
    
3. Calculate the actual MAC cost of every candidate rung.
    
4. Analyze achievable whole-model MAC reductions.
    
5. Check common operating points across comparison methods.
    
6. Refine the compression ladder if necessary.
    
7. Finalize the primary MAC budgets and matching tolerance.
    
8. Proceed with the full candidate database and evolutionary experiments.
    

---

**Central objective:** Before running the computationally expensive evolutionary search, we want to verify that our compression candidates can reach the intended MAC budgets with sufficiently fine-grained choices and that all comparison methods can be evaluated at comparable realized compression levels.

This prevents us from discovering too late that our proposed experimental budgets are unreachable or that our comparisons are not sufficiently fair.