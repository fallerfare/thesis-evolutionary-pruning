> **Alignment-v2 note (2026-12-09).** This map describes the pre-cutover per-linear prototype and
> is kept for history. The executed pipeline is now block-level (48 units), uses the v2 database,
> the explicit D1 attention mapping, the actual-MAC budget band, separated splits, and the
> config/hash workflow. See `HANDOFF.md`, `README.md`, and
> `docs/misc/CONTRACT_ALIGNMENT_IMPLEMENTATION_updated.md` for the current execution path.

- **Current implementation:** What your existing pipeline document says the code currently does.
- **Thesis contract:** What the intended EvoHybrid-SLM methodology requires.
- **Verification needed:** Details that the current pipeline map does not establish and that should be checked against the source code.
# **EvoHybrid-SLM Pipeline Map**

_A functional and architectural map of the current EvoHybrid pipeline, including its functions, data structures, execution flow, mathematical operations, and handoff points._

## **0. Pipeline Overview**

The EvoHybrid pipeline consists of six major stages:

1. **Model preparation and module discovery** — load the language model and identify the linear layers that can be compressed.
2. **Calibration and covariance collection** — collect input activations and calculate covariance matrices for the target modules.
3. **Database construction** — generate OBS pruning and whitened-SVD candidates at different compression levels.
4. **MAC accounting and search-problem construction** — represent candidate configurations and calculate their compute costs.
5. **Evolutionary search** — search for a combination of compression operators and levels that minimizes model-level KL divergence.
6. **Model compression and evaluation** — apply the selected candidates and evaluate the resulting model.

The overall flow is:

```
                 MODEL
                   |
                   v
          Module Discovery
                   |
                   v
          Calibration Data
                   |
                   v
          Hessian Collection
                   |
                   v
          Database Construction
             /           \
            v             v
        OBS Pruning    Whitened SVD
            \             /
             v           v
             Hybrid Database
                   |
                   v
           Search Problem
                   |
                   v
          Evolutionary Search
                   |
                   v
          Selected Allocation
                   |
                   v
           Model Compression
                   |
                   v
           Model Evaluation
                   |
                   v
          KL / PPL / Results
```

**Important distinction:** This describes the current prototype. Several stages currently operate on independent linear layers rather than the block-coupled units required by the thesis contract.

## **1. Model Preparation and Module Discovery**

**File:** `src/evohybrid/qwen_model.py`

### **1.1 Module discovery**

**Function:**

```
discover_modules(model: Qwen2ForCausalLM)
```

**Purpose:**

Identify which linear layers in the language model can be compressed and create a specification for each one.

**Input:**

- A loaded `Qwen2ForCausalLM` model.
- The model is expected to be in evaluation mode.

**Output:**

A list of `ModuleSpec` objects.

Each specification contains:

| Attribute     | Description                     | Example                        |
| ------------- | ------------------------------- | ------------------------------ |
| `name`        | Internal module identifier      | `L0.down_proj`                 |
| `path`        | Hugging Face module path        | `model.layers.0.mlp.down_proj` |
| `kind`        | Module category                 | `mlp` or `attention`           |
| `allowed_ops` | Available compression operators | `{"prune", "svd"}`             |
| `d_in`        | Input dimension                 | Matrix input width             |
| `d_out`       | Output dimension                | Matrix output width            |

The discovered modules are also used to construct a dictionary of references to the actual `nn.Linear` layers.

### **1.2 Current discovery behavior**

The current implementation discovers independent linear layers.

For example, a transformer layer may expose:

```
L0.q_proj
L0.o_proj
L0.down_proj
```

The current pipeline does not represent the complete attention or MLP block as a single compression unit.

### **1.3 Thesis contract requirement**

The intended database units are:

| Block     | Matrices                              | Compression unit    |
| --------- | ------------------------------------- | ------------------- |
| Attention | `q_proj` + `o_proj`                   | One attention block |
| MLP       | `gate_proj` + `up_proj` + `down_proj` | One MLP block       |
|           |                                       |                     |

The distinction matters because pruning one component of a block can affect the dimensions and compute costs of other components.

For example, removing an MLP intermediate channel must affect:

- One row of `gate_proj`.
- One row of `up_proj`.
- The corresponding column of `down_proj`.

The database must account for these changes together.

**Next consumer:** `collect_hessians()`

## **2. Calibration and Covariance Collection**

**File:** `src/evohybrid/qwen_model.py`

### **2.1 Hessian collection**

**Function:**

```
collect_hessians(
    model,
    linear_dict,
    calib_input,
    batch_size,
    device,
)
```

**Purpose:**

Collect input activations from the target linear layers and use them to construct covariance matrices.

In this pipeline, the term _Hessian_ refers to an activation covariance approximation. It is not a full loss Hessian.

### **2.2 Inputs**

| Input         | Description                                            |
| ------------- | ------------------------------------------------------ |
| `model`       | Loaded language model                                  |
| `linear_dict` | Dictionary mapping module names to `nn.Linear` objects |
| `calib_input` | Token IDs with shape `(tokens, seq_len)`               |
| `batch_size`  | Number of sequences processed per batch                |
| `device`      | Execution device                                       |

### **2.3 Processing flow**

1. Register forward hooks on each target linear layer.
2. Split the calibration tokens into batches.
3. Run the model forward.
4. Extract the input activations received by each target linear layer.
5. Accumulate their covariance matrices.
6. Remove the hooks.
7. Normalize the accumulated matrices.

The accumulation operation is:

```
H[n].addmm_(X_linear.t(), X_linear)
```

Conceptually:

$$
H = X^T X
$$

where $X$ contains the input activation vectors collected for a particular linear layer.

Depending on the exact activation orientation and implementation, the resulting matrix has dimensions:

$$
H \in \mathbb{R}^{d_{\text{in}}\times d_{\text{in}}}
$$

Each target module receives its own covariance matrix.

### **2.4 Calibration data categories**

The pipeline map identifies three data categories:

| Dataset key | Purpose                                     |
| ----------- | ------------------------------------------- |
| `cov`       | Covariance collection for OBS and SVD       |
| `eval`      | Reconstruction-error and fitness evaluation |
| `test`      | Held-out evaluation                         |

The map says Hessian collection is called separately for `cov` and `eval`, while the database builder receives a dictionary containing all three keys.

**Verification needed:** Document precisely how the three datasets are created, whether they are tokenized independently, and how the `test` data is consumed. The current map does not establish those details.

Also verify the covariance normalization. Dividing accumulated covariance by the number of batches is not necessarily equivalent to dividing by the total number of activation vectors, especially if batches have different sizes.

### **2.5 Why covariance is needed**

Both compression operators use activation statistics.

- OBS uses covariance information to estimate the effect of removing weights or structural groups.
- Whitened SVD uses covariance information to transform the weight matrix before decomposition.

This gives both operators an activation-aware approximation of reconstruction quality.

**Next consumer:** `database.py`

## **3. Database Construction**

**File:** `src/evohybrid/database.py`

The database is the central intermediate artifact of EvoHybrid.

Instead of generating compressed weights during every evolutionary-search iteration, the pipeline generates candidate compressed representations in advance.

The search algorithm then selects among those stored candidates.

### **3.1 Hessian damping**

**Function:**

```
damped_hessian(H, damping=0.01)
```

**Purpose:**

Improve numerical stability before matrix inversion or Cholesky decomposition.

The operation is:

$$
H_{\text{damped}} = H+ \lambda\frac{\operatorname{tr}(H)}{d}I
$$

where:

- $H$ is the original covariance matrix.
- $d$ is its dimension.
- $\lambda$ is the damping coefficient.
- $I$ is the identity matrix.

The current default is:

$$
\lambda=0.01
$$

The damped matrix is subsequently used by OBS and SVD.

### **3.2 OBS pruning**

**Function:**

```
obs_prune_snapshots(W, H, n_removed_list)
```

**Purpose:**

Generate compressed weight matrices by removing input channels while compensating the remaining weights using second-order information.

**Inputs:**

- $W$: Original weight matrix.
- $H$: Damped covariance matrix.
- `n_removed_list`: Requested numbers of removed channels.

For a linear layer:

$$
Y=XW^T
$$

OBS attempts to minimize the reconstruction change caused by removing selected input channels.

#### **Current implementation**

The pipeline map describes the following procedure:

1\. Compute the inverse covariance:

$$
H^{-1}
$$

2\. Calculate importance scores for the remaining columns:

$$
s_j = \frac{\|W_{:,j}\|_2^2} {(H^{-1})_{jj}}
$$

3. Select the least important column.
4. Calculate a compensation update.
5. Update the inverse covariance using a rank-one downdate.
6. Repeat until the requested number of columns has been removed.
7. Store the remaining indices and updated weights.

The current implementation produces snapshots at different pruning levels.

#### **Current limitation**

The current implementation performs greedy single-channel pruning.

It does not implement the thesis contract's structural group removal.

#### **Thesis contract requirement**

| Target    | Required pruning unit                                |
| --------- | ---------------------------------------------------- |
| MLP       | Intermediate channels in multiples of 32             |
| Attention | Whole attention heads, each containing 64 dimensions |

For MLP pruning, the corresponding rows and columns across all three matrices must be updated together.

For attention pruning, the operation must remove whole heads, affecting the relevant `q_proj` output dimensions and `o_proj` input dimensions. K/V are excluded under the contract's GQA design.

**Important:** The current single-column OBS implementation should not be treated as equivalent to the required group-aware OBS implementation.

### **3.3 Whitened SVD**

**Function:**

```
whitened_svd_factors(W, H)
```

**Purpose:**

Generate a low-rank representation of a weight matrix while taking input activation covariance into account.

Ordinary truncated SVD minimizes an unweighted matrix reconstruction error.

Whitened SVD instead transforms the weight matrix using activation statistics.

#### **Current implementation**

First, calculate the Cholesky factor:

$$
H=LL^T
$$

Then transform the weight matrix:

$$
\widetilde W=WL
$$

Perform SVD:

$$
\widetilde W=U\Sigma V^T
$$

The implementation stores:

$$
A=U\Sigma
$$

$$
B=V^TL^{-1}
$$

Therefore:

$$
W'=AB
$$

or:

$$
W'=U\Sigma V^TL^{-1}
$$

For a truncated rank $r$:

$$
W'_r=A_{:,1:r}B_{1:r,:}
$$

The same decomposition can serve multiple ranks by slicing the stored factors.

#### **Current storage representation**

The current map describes asymmetric factors:

```
A = U * S
B = solve_triangular(L.T, Vt.T).T
```

This representation is mathematically equivalent to the factorized reconstruction above.

The thesis contract describes an alternative balanced factorization:

$$
A=U_r\Sigma_r^{1/2}
$$

$$
B=\Sigma_r^{1/2}V_r^TL^{-1}
$$

Both representations produce the same reconstructed weight matrix when applied consistently, but their stored factor values differ.

#### **Current limitation**

The current database only provides SVD candidates for the modules that allow SVD.

The pipeline map identifies `o_proj` and `down_proj` as the current SVD scope, with `q_proj` not currently supported.

#### **Thesis contract requirement**

SVD must cover:

- Attention: `q_proj` and `o_proj`.
- MLP: `gate_proj`, `up_proj`, and `down_proj`.
- Exclude `k_proj` and `v_proj`.

All matrices within a block use a shared compression fraction for each candidate rung.

### **3.4 Proxy reconstruction error**

**Function:**

```
local_block_error(y_cand, y_dense)      # executed block-output error; no analytic proxy
```

**Purpose:**

Estimate the local reconstruction quality of a compressed weight matrix.

The current implementation uses:

$$
E = \frac{ \|(W-W')L\|_F^2 }{ \|WL\|_F^2 }
$$

where $L$ is the Cholesky factor of the damped covariance matrix.

This measures relative reconstruction error in whitened weight space.

Interpretation:

| Value                | Meaning                            |
| -------------------- | ---------------------------------- |
| 0                    | No reconstruction error            |
| Small positive value | Small local reconstruction change  |
| Large positive value | Larger local reconstruction change |

This value is useful for comparing candidate quality locally.

However, it is not the same as model-level KL divergence.

A candidate with lower local reconstruction error does not necessarily produce lower KL divergence after the compressed model runs through the entire transformer.

### **3.5 Database building**

**Function:**

```
build_database(
    model,
    calib,
    out_dir,
    model_id,
    grid,
    device,
    store_dtype,
    log,
    calib_meta,
)
```

**Purpose:**

Generate and serialize the available compression candidates.

#### **Processing flow**

For every discovered module:

1. Retrieve the corresponding covariance matrix.
2. Apply Hessian damping.
3. Generate dense, OBS, and SVD candidates as allowed.
4. Calculate the MAC cost of each candidate.
5. Calculate the local reconstruction error.
6. Store the candidate information.
7. Write the database manifest and module files.

#### **Candidate structure**

Conceptually, each candidate needs to identify:

| Field                     | Purpose                               |
| ------------------------- | ------------------------------------- |
| Module identity           | Which module the candidate belongs to |
| Operator                  | Dense, OBS pruning, or SVD            |
| Compression level         | Requested compression rung            |
| Actual MACs               | Compute cost of the candidate         |
| Proxy error               | Local reconstruction error            |
| Compressed representation | Kept indices/weights or SVD factors   |

The exact serialized schema should be verified from the actual database classes and saved files. The current map confirms that a manifest and per-module `.safetensors` files are written, but does not provide their complete field layout.

#### **Why precompute candidates?**

Suppose a module has:

- 1 dense representation.
- 5 OBS candidates.
- 5 SVD candidates.

The database can store these candidates once.

The evolutionary algorithm can then choose among them without repeatedly performing matrix inversion, pruning, or SVD decomposition.

Illustrative example only; not a claim about the actual number of candidates in the current database.

**Output:** `HybridDatabase`

**Next consumer:** `SearchProblem`

## **4. MAC Accounting and Candidate Levels**

**File:** `src/evohybrid/algorithm.py`

This stage connects the database candidates to the optimization problem.

The search algorithm needs to know not only which candidates are available, but also how much computation each candidate saves.

### **4.1 Level grid**

**Class:**

```
LevelGrid(step=0.05, max_level=18)
```

**Methods:**

| Method              | Purpose                                              |
| ------------------- | ---------------------------------------------------- |
| `levels()`          | Returns the available compression levels             |
| `level_for(target)` | Finds the closest level to a requested MAC reduction |

With the current configuration:

$$
0,\ 0.05,\ 0.10,\ \ldots,\ 0.90
$$

Each level represents a target compression fraction.

For example:

- Level 0: dense.
- Level 1: approximately 5% target reduction.
- Level 2: approximately 10% target reduction.

The exact relationship between a level and the resulting candidate depends on the module dimensions and the candidate-generation logic.

### **4.2 How a level becomes a candidate**

A level is not itself a compressed weight matrix.

It is a requested compression amount that must be translated into an operator-specific candidate.

For example:

**OBS:**

A target compression level is translated into a number of columns to remove.

**SVD:**

A target compression level is translated into a retained matrix rank.

The current map does not fully specify the conversion formulas used by the implementation. Those should be documented directly from the candidate-generation code.

The thesis contract specifies:

$$
r = \operatorname{int} \left( \frac{(1-f)mn}{m+n} \right)
$$

for an SVD compression fraction $f$, where $m$ and $n$ are matrix dimensions.

It also specifies architecture-aware pruning rungs:

- MLP: approximately 10% steps, using multiples of 32 channels.
- Attention: one head per rung, equivalent to 6.25% of the attention block's head dimensions.

### **4.3 Ladder entry**

**Class:**

```
LadderEntry
```

Attributes:

| Attribute     | Description                   |
| ------------- | ----------------------------- |
| `op`          | `dense`, `prune`, or `svd`    |
| `level`       | Compression level             |
| `actual_macs` | Per-token compute cost        |
| `block_error` | Executed block-output error, in-sample on `cov[:16]` (the analytic proxy was retired 2026-12-13) |

The ladder entry connects a candidate's identity to its cost and estimated local quality.

### **4.4 Actual MAC accounting**

For a linear matrix:

$$
MACs=m\times n
$$

where $m$ and $n$ are the matrix output and input dimensions.

The MAC reduction of a candidate is:

$$
\Delta MACs = MACs_{\text{dense}}-MACs_{\text{compressed}}
$$

The total realized reduction is:

$$
R= \frac{ MACs_{\text{dense,total}}- MACs_{\text{compressed,total}} }{ MACs_{\text{dense,total}} }
$$

#### **Current limitation**

The current pipeline counts the compressed matrix independently.

The contract instead requires block-level accounting.

For example:

- An MLP pruning operation must credit the savings from `gate_proj`, `up_proj`, and `down_proj` together.
- Attention head removal must credit the corresponding `q_proj` and `o_proj` savings.

The thesis contract also requires the budget to be enforced using actual MAC costs rather than merely nominal compression levels.

### **4.5 Search problem**

**Class:**

```
SearchProblem
```

Attributes:

| Attribute          | Purpose                                            |
| ------------------ | -------------------------------------------------- |
| `specs`            | Module specifications                              |
| `ladders`          | Available candidate entries                        |
| `grid`             | Compression-level definition                       |
| `target`           | Target MAC reduction                               |
| `weights`          | Per-module budget weights                          |
| `selection_groups` | Groups of modules used for allocation and mutation |

Methods:

| Method                        | Purpose                                           |
| ----------------------------- | ------------------------------------------------- |
| `init_chromosome()`           | Generates an initial allocation                   |
| `entries(chromosome)`         | Resolves a chromosome into database entries       |
| `realised_reduction(entries)` | Calculates realized MAC reduction                 |
| `check_budget(entries)`       | Checks whether an allocation satisfies the budget |

**Current limitation:** The pipeline map describes the budget check as nominal rather than an actual-MAC constraint.

**Contract requirement:** The final allocation must satisfy the actual MAC budget, using rounding toward more compression or allocation repair when necessary.

## **5. Evolutionary Search**

**File:** `src/evohybrid/algorithm.py`

The evolutionary algorithm searches for a good combination of compression operators and compression levels.

Rather than deciding in advance that every attention layer should use SVD or every MLP layer should use OBS, it searches over the candidate database.

### **5.1 Chromosome representation**

**Current representation:**

```
(levels: np.ndarray, ops: np.ndarray)
```

Both arrays have one element per discovered module.

Conceptually:

```
Module 0: (OBS, level 2)
Module 1: (SVD, level 3)
Module 2: (OBS, level 1)
...
```

A chromosome represents one complete compressed-model configuration.

### **5.2 Mutation**

**Function:**

```
mutate(parent, problem, rng)
```

The mutation function creates a new candidate allocation from an existing one.

The current map describes three types of mutation.

**Level switch**

Changes the compression level of a module, with a budget-neutral swap within a selection group.

For example:

```
Module A: level 2 → level 3
Module B: level 3 → level 2
```

This reallocates compression between modules.

**Cross-type move**

Moves counted MACs between the two block types: one rung up in one block type and one rung down in the
other. A single rung pair does not cancel (one MLP rung is about eleven attention rungs at 0.5B), so the band
repair absorbs the remainder, and the child is kept only if the type's MAC total actually changed.
Consequence: the attention/MLP split is a searched quantity, reported per run as `per_type`,
`init_per_type` and `attention_share_shift`.

**Operator switch**

Changes the selected compression method.

For example:

```
Module A: OBS → SVD
```

#### **Current limitation**

None: the operator switch is independent of the level change, and the level change is no longer restricted
to one block type — the cross-type move covers that case.

#### **Thesis contract requirement**

Operator identity must be independently mutable at the same compression rung.

That allows the search to compare OBS and SVD at equivalent compression levels rather than requiring a level change to switch operators.

### **5.3 Evolution**

**Function:**

```
evolve(problem, fitness_fn, generations, lam, seed)
```

The current implementation uses an elitist evolutionary process.

The documented procedure is:

1. Generate an initial parent.
2. Generate `lam` offspring using mutation.
3. Evaluate the fitness of each offspring.
4. Compare the parent with all offspring.
5. Keep the best candidate.
6. Repeat for the requested number of generations.

The selection rule is:

$$
p_{t+1}= \arg\min_{x\in\{p_t,o_1,\ldots,o_\lambda\}}F(x)
$$

where $F(x)$ is the fitness function.

This is an elitist $(1+\lambda)$ strategy.

### **5.4 Thesis contract configuration**

The intended primary configuration is:

| Parameter       | Contract value            |
| --------------- | ------------------------- |
| Search strategy | Elitist $(1+\lambda)$ |
| $\lambda$   | 16                        |
| Generations     | 200                       |
| Random seeds    | At least 3                |
| Fitness         | Model-level KL divergence |
| Fine-tuning     | None inside search        |

The contract permits reducing the search to approximately 8 offspring and 100 generations if computational constraints require it, with the reduction documented.

## **6. Fitness Evaluation**

**File:** `src/evohybrid/qwen_model.py`

### **6.1 KL fitness**

**Class:**

```
KLFitness
```

**Purpose:**

Evaluate how closely a compressed model reproduces the output distribution of the original dense model.

The dense model acts as the teacher.

The compressed model acts as the student.

The fitness function compares their output distributions.

Conceptually:

$$
D_{KL}(P_{\text{dense}}\parallel P_{\text{compressed}})
$$

For a token position:

$$
D_{KL}(P\parallel Q) = \sum_i P(i)\log\frac{P(i)}{Q(i)}
$$

where:

- $P$ is the dense model's output distribution.
- $Q$ is the compressed model's output distribution.

The search tries to minimize this divergence.

### **6.2 Evaluation lifecycle**

The pipeline map identifies these operations:

1. Receive a set of selected database entries.
2. Apply the compressed entries to the model.
3. Run the model forward.
4. Collect logits.
5. Calculate KL divergence.
6. Return the fitness value.

The current `KLFitness` interface is:

```
KLFitness(
    model,
    comp,
    db,
    calib_eval,
)
```

Its `__call__()` method evaluates a set of entries, while `_kl()` performs the forward-pass and KL calculation.

### **6.3 Why KL rather than proxy error?**

These metrics measure different things.

| Metric                     | What it evaluates                                           | Level       |
| -------------------------- | ----------------------------------------------------------- | ----------- |
| Proxy reconstruction error | How much a matrix changes after compression                 | Local       |
| KL divergence              | How much the compressed model's output distribution changes | Model-level |

Proxy error is computationally cheaper and can be useful for preliminary comparisons.

KL is more directly connected to the behavior of the compressed language model.

### **6.4 Current limitation**

The current map says that KL fitness is evaluated on the `eval` set, which is also used during search.

This means the search optimizes performance on that set.

The contract requires a separate held-out test evaluation.

The intended separation is:

| Data           | Purpose                                              |
| -------------- | ---------------------------------------------------- |
| Calibration    | Build covariance matrices and compression candidates |
| Search fitness | Guide evolutionary optimization                      |
| Test           | Report held-out KL and perplexity                    |

The test set must not be used to choose the best allocation.

### **6.5 Model state management**

The map identifies these `ModelCompressor` methods:

- `apply(entries, db)`
- `set_dense()`
- `restore()`

However, it does not fully document how the implementation handles repeated fitness evaluations.

This should be verified carefully:

- Are original dense weights retained?
- Does applying a new allocation overwrite the previous allocation?
- Does restoring the model return every module to its original weights?
- Are teacher logits cached?
- Are unchanged model components recomputed for every candidate?

These details matter because evolutionary search may evaluate hundreds or thousands of candidate configurations.

## **7. Model Compression**

**File:** `src/evohybrid/qwen_model.py`

### **7.1 ModelCompressor**

**Class:**

```
ModelCompressor
```

**Purpose:**

Apply selected database entries to the language model.

Methods:

| Method               | Purpose                                       |
| -------------------- | --------------------------------------------- |
| `apply(entries, db)` | Activates selected compressed representations |
| `set_dense()`        | Reverts modules to dense mode                 |
| `restore()`          | Restores original weights                     |

### **7.2 HybridLinear**

**Class:**

```
HybridLinear
```

This module provides an interface for using different representations of a linear layer.

The documented methods are:

```
set_prune(idx, weight)
set_svd(A, B)
set_dense()
```

Conceptually, the layer can operate in three modes:

**Dense mode**

$$
y=xW^T
$$

**OBS pruning mode**

Uses the stored pruned weight matrix and retained indices.

**SVD mode**

Uses the stored low-rank factors:

$$
y=xB^TA^T
$$

The exact forward implementation should be checked to confirm tensor orientations and whether the SVD representation actually avoids constructing the full dense matrix.

### **7.3 Important distinction**

The current `HybridLinear` design supports compression at the individual linear-layer level.

The thesis contract requires block-level candidate selection.

This means the eventual block-level design may need to coordinate multiple compressed linear layers rather than simply applying an independent `HybridLinear` candidate to each one.

## **8. Perplexity and Final Evaluation**

**File:** `src/evohybrid/qwen_model.py`

### **8.1 Perplexity**

**Function:**

```
perplexity(model, test_input, batch_size)
```

**Purpose:**

Measure how well the compressed model predicts the test text.

The calculation is based on cross-entropy:

$$
PPL=\exp(\mathcal{L})
$$

where $\mathcal{L}$ is the average token-level negative log-likelihood.

Lower perplexity indicates better next-token prediction performance.

### **8.2 Evaluation metrics**

The thesis contract specifies:

| Metric                | Purpose                                    |
| --------------------- | ------------------------------------------ |
| KL divergence         | Distribution similarity to the dense model |
| WikiText-2 perplexity | Language-model prediction quality          |
| ARC-e                 | Reasoning benchmark                        |
| ARC-c                 | Reasoning benchmark                        |
| PIQA                  | Physical commonsense reasoning             |
| HellaSwag             | Commonsense reasoning                      |
| WinoGrande            | Coreference and commonsense reasoning      |
| Parameter count       | Model-size comparison                      |
| Measured latency      | Runtime performance                        |

MMLU is optional.

### **8.3 Evaluation separation**

The final test evaluation should be independent of the search fitness evaluation.

In particular:

- Search fitness should use the search dataset.
- Test KL should use held-out test data.
- Test perplexity should use the same held-out evaluation context.
- Search-optimized KL should not be reported as though it were an independent test result.

## **9. Baselines**

**File:** `src/evohybrid/baselines.py`

### **9.1 Current baseline implementation**

**Function:**

```
uniform_entries(db, level, op)
```

**Purpose:**

Generate an allocation in which modules use a common compression level and operator.

The current map identifies:

| Baseline           | Description                       |
| ------------------ | --------------------------------- |
| Dense              | No compression                    |
| Uniform prune-only | OBS candidates                    |
| Uniform SVD-only   | SVD where available, OBS fallback |
| Uniform default    | Search starting configuration     |

### **9.2 Missing contract baselines**

The thesis contract requires comparisons with:

| Baseline            | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| Prune-only search   | Evolutionary search restricted to OBS                      |
| SVD-only search     | Evolutionary search restricted to SVD                      |
| Fixed operator rule | Attention-SVD, MLP-OBS                                     |
| Uniform allocation  | Uniform compression allocation                             |
| Random search       | Random candidate allocation under the same budget          |
| Dynamic programming | ~~Optional additional allocation baseline~~ **withdrawn 2026-12-13** (B09): outside the research question |

All baselines should use consistent module scope, MAC budgets, and evaluation procedures.

The fixed attention-SVD/MLP-OBS baseline is particularly important because it tests whether evolutionary search improves on a predetermined operator-selection rule.

## **10. CLI and Execution Flow**

The current pipeline map identifies these command-line entry points:

| CLI operation                | Purpose                                      |
| ---------------------------- | -------------------------------------------- |
| `database.py build`          | Build the candidate database                 |
| `database.py info`           | Display database information                 |
| `algorithm.py` in KL mode    | Run evolutionary search using model-level KL |
| `algorithm.py` in proxy mode | Run search using local reconstruction error  |

### **10.1 Database build lifecycle**

The conceptual execution sequence is:

```
CLI arguments
     |
     v
Load model
     |
     v
Discover modules
     |
     v
Prepare calibration data
     |
     v
Collect covariance matrices
     |
     v
Build compression candidates
     |
     v
Calculate candidate MACs and errors
     |
     v
Serialize database
```

### **10.2 Search lifecycle**

```
CLI arguments
     |
     v
Load database
     |
     v
Construct SearchProblem
     |
     v
Initialize chromosome
     |
     v
Run evolutionary search
     |
     v
Evaluate candidate fitness
     |
     v
Select best allocation
     |
     v
Save results
```

**Verification needed:** The exact CLI entry-point functions, argument names, default values, model-loading sequence, and result-writing functions are not described in the current pipeline map. These should be added from the actual CLI source code rather than inferred from the function-level architecture.

## **11. Database and Result Artifacts**

### **11.1 Database artifacts**

The current pipeline map confirms that database construction writes:

```
out_dir/
    manifest.json
    per-module .safetensors files
```

The manifest records information such as:

- Module specifications.
- Compression grid.
- Calibration metadata.

The module files store the candidate representations.

### **11.2 Conceptual database organization**

```
HybridDatabase
│
├── specs
│   ├── ModuleSpec 0
│   ├── ModuleSpec 1
│   └── ...
│
├── ladders
│   ├── Module 0
│   │   ├── Dense
│   │   ├── OBS candidates
│   │   └── SVD candidates
│   │
│   ├── Module 1
│   │   ├── Dense
│   │   ├── OBS candidates
│   │   └── SVD candidates
│   │
│   └── ...
│
└── manifest metadata
```

This is a conceptual representation, not a verified description of the exact Python object layout.

### **11.3 Search results**

The current map identifies `EvolutionResult` as the result returned by `evolve()`.

The thesis contract additionally requires experiment records containing:

- Model and configuration.
- Random seed.
- Target budget.
- Realized MAC reduction.
- Best allocation.
- The attention/MLP split as searched (`per_type`, `init_per_type`, `attention_share_shift`) and the
  mutation counts, so it is visible whether the cross-type move fired at all.
- Search history.
- Test metrics.

The exact output format and filenames should be documented from the actual result-writing code.

## **12. Contract Deviations Summary**

The following table compares the current implementation described in this document against the thesis contract.

| Area                 | Current implementation                                 | Thesis contract                                         | Severity |
| -------------------- | ------------------------------------------------------ | ------------------------------------------------------- | -------- |
| Module discovery     | Independent linear layers                              | Coupled attention and MLP blocks                        | High     |
| Database granularity | Per-linear candidates                                  | Block-level candidates                                  | High     |
| OBS pruning          | Greedy single-channel pruning                          | Group-aware OBS compensation                            | High     |
| MLP pruning          | Individual matrix columns                              | Joint gate/up/down intermediate-channel removal         | High     |
| Attention pruning    | Individual matrix columns                              | Whole-head removal                                      | High     |
| SVD scope            | `o_proj`, `down_proj`                                  | `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | High     |
| MAC ladder           | Shared 5% grid                                         | Architecture-aware block-specific rungs                 | Medium   |
| MAC accounting       | Per-matrix cost                                        | Coupled block-level cost                                | High     |
| Budget enforcement   | Nominal budget checking                                | Actual-MAC constraint                                   | High     |
| Operator mutation    | Tied to level change                                   | Independent same-rung operator switch                   | Medium   |
| Search fitness       | KL on evaluation set                                   | Separate search and held-out test sets                  | High     |
| Baselines            | Partial baseline set                                   | Prune-only, SVD-only, fixed rule, uniform, random       | Medium   |
| Search repetitions   | Current map does not establish multiple seeds          | At least three seeds                                    | High     |
| CLI documentation    | Commands identified, orchestration not fully described | Reproducible execution flow                             | Medium   |
| Result reporting     | Result object identified                               | Full experiment records and test metrics                | Medium   |

## **13. Verification and Testing Requirements**

The pipeline map explains the architecture, but individual components also need mathematical and implementation tests.

These tests are important because a function can execute successfully while implementing the wrong mathematical operation.

### **13.1 OBS validation**

Verify that the group-aware OBS update matches a reference least-squares refit of the retained weights.

The test should establish that the compensation formula produces the expected result for a small controlled example.

### **13.2 Whitened-SVD validation**

Verify that:

$$
W'=A_rB_r
$$

matches the expected truncated whitened reconstruction.

The discarded singular values should account for the reconstruction error in whitened space.

### **13.3 Structural pruning validation**

Verify:

- Removing MLP intermediate rows is equivalent to removing the matching `down_proj` columns.
- Removing attention heads is equivalent to removing the corresponding `o_proj` input columns.
- Group-level MAC savings match the actual changed dimensions.

### **13.4 MAC accounting validation**

Test:

1. Dense matrix MAC calculations.
2. Compressed matrix MAC calculations.
3. Block-level MAC accounting.
4. Whole-model MAC accounting.
5. Actual budget enforcement.

The treatment of `lm_head` is locked: its output projection is **included** in the counted MACs
(136,134,656 of 493,961,216 per token, 27.56%), the embedding lookup is excluded, and the attention
score and attention-weighted value products are excluded. The counted quantity is
"counted linear-projection MACs per processed token", not the model's complete computational cost.

### **13.5 Attention forward validation**

Attention compression must be evaluated through the actual Hugging Face model forward path.

The implementation needs to preserve the correct behavior involving:

- Attention biases.
- RoPE.
- The model's actual attention implementation.

Before evaluating compressed attention, verify that the reconstructed dense block reproduces the original dense block's output.

### **13.6 Hardware and performance validation**

The contract sets an 8 GB peak VRAM limit.

Important implementation considerations include:

- Chunking logits because of the large vocabulary.
- Caching teacher outputs.
- Avoiding unnecessary recomputation.
- Monitoring GPU and system memory.
- Recording runtime and peak memory.

## **14. Important Implementation Questions Still to Resolve**

These are not necessarily bugs. They are areas where the current pipeline map does not provide enough detail to establish the exact behavior.

| Question                                                              | Why it matters                                                               |
| --------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| How exactly are calibration datasets created?                         | Determines whether covariance, search, and test data are properly separated. |
| How is covariance normalized?                                         | Affects the numerical values used by OBS and SVD.                            |
| How are requested compression levels converted into pruning counts?   | Determines the actual candidate compression.                                 |
| How are SVD ranks calculated in the current code?                     | Determines the actual MAC savings.                                           |
| How are candidate weights and factors serialized?                     | Important for database integrity and reload behavior.                        |
| Does model restoration fully recover original weights?                | Prevents contamination between fitness evaluations.                          |
| Are teacher logits cached?                                            | Can substantially affect search runtime and memory.                          |
| How is the final budget repaired if an allocation exceeds the target? | Required for strict actual-MAC constraints.                                  |
| How are duplicate candidates handled?                                 | Affects search efficiency and evaluation counts.                             |
| How are experiment results saved?                                     | Required for reproducibility.                                                |

## **15. Recommended Reading Order**

If you're using this document to learn the codebase, I recommend following this order rather than reading every function in sequence.

| Order | Component                                | What you should understand                       |
| ----- | ---------------------------------------- | ------------------------------------------------ |
| 1     | `qwen_model.py` — discovery              | How the model's layers are identified            |
| 2     | `qwen_model.py` — Hessian collection     | How activations become covariance matrices       |
| 3     | `database.py` — OBS                      | How pruning candidates are generated             |
| 4     | `database.py` — SVD                      | How low-rank candidates are generated            |
| 5     | `database.py` — database build           | How candidates are stored                        |
| 6     | `algorithm.py` — MAC accounting          | How candidate costs become a budget              |
| 7     | `algorithm.py` — chromosome and mutation | How a candidate model is represented and changed |
| 8     | `algorithm.py` — evolution               | How the search selects better allocations        |
| 9     | `qwen_model.py` — fitness and compressor | How a candidate allocation is evaluated          |
| 10    | Evaluation and baselines                 | How experimental results are produced            |
