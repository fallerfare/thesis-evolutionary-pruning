## **Complete implementation gaps and deviations**

|#|Area|Current situation|Required action / thesis contract|
|---|---|---|---|
|**1**|Database generation flow|You haven't fully traced how target modules are discovered, calibrated, compressed, and stored.|Understand and verify the complete database-generation pipeline, from model loading and module discovery to OBS/SVD candidate generation and serialization.|
|**2**|Model agnosticism|Current implementation uses Qwen-oriented module discovery and assumptions.|Introduce model adapters so the pipeline can support compatible architectures beyond Qwen2.5-0.5B, without hardcoding dimensions or layer paths.|
|**3**|MAC ladder|Current implementation uses a shared 5% compression-level grid.|Implement architecture-aware, block-specific rungs: MLP steps based on intermediate-channel groups and attention steps based on whole heads.|
|**4**|Evolutionary algorithm|Current implementation has a (1+λ) search, but its internal mechanics and mutation behavior need to be understood and checked.|Implement the contract's elitist (1+λ) search, including budget-neutral level swaps and independent same-rung operator switches.|
|**5**|Database granularity|Independent linear layers (`down_proj`, `o_proj`, `q_proj`).|Introduce coupled attention and MLP block units.|
|**6**|OBS|Greedy individual-channel pruning.|Implement group-aware OBS compensation, including joint removal of intermediate MLP channels and attention heads.|
|**7**|SVD scope|Currently covers `down_proj` and `o_proj`.|Include `q_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`, with the contract's shared compression fraction per block. Exclude `k_proj` and `v_proj`.|
|**8**|MAC budget enforcement|Uses nominal weighted compression levels.|Enforce the actual total MAC constraint, rounding toward more compression or repairing allocations when necessary.|
|**9**|Operator mutation|Operator changes are tied to compression-level changes.|Allow independent operator switches at the same compression rung.|
|**10**|Evaluation data|Search KL is evaluated on `eval`; final perplexity is evaluated on `test`.|Add test KL using the same context length as test perplexity. Keep calibration, search-fitness, and final-test data separate.|
|**11**|Baselines|Only partially implemented.|Add prune-only, SVD-only, fixed attention-SVD/MLP-prune, uniform allocation, and random-search baselines using consistent scope and search budgets.|
|**12**|Reproducibility|Single seed per invocation.|Run at least three seeds and record configurations, budgets, realized MACs, allocations, histories, and test metrics.|

### **Additional contract requirements worth tracking**

Important implementation requirements that should be verified before considering the pipeline complete.

|#|Area|Current situation / concern|Required action / thesis contract|
|---|---|---|---|
|**13**|Attention evaluation|Attention compression needs to account for biases and RoPE correctly.|Evaluate attention through the actual Hugging Face forward pass, including biases and RoPE. Verify dense block reconstruction first.|
|**14**|Mathematical validation|Individual operator tests exist, but the full contract's mathematical checks need verification.|Test OBS joint updates against least-squares refitting, whitened-SVD error against discarded singular values, and structural equivalence of coupled pruning.|
|**15**|MAC accounting validation|Actual MAC accounting needs to cover the complete intended scope.|Test block-level and whole-model counted-MAC calculations. `lm_head` is locked in (136,134,656 of 493,961,216 per token); attention score/value products and the embedding lookup are locked out.|
|**16**|Hardware optimization|The contract specifies a peak VRAM limit of 8 GB.|Implement chunked logits, teacher-output caching, and avoidance of recomputing unchanged prefixes.|
|**17**|Evaluation metrics|Current prototype emphasizes KL and WikiText-2 perplexity.|Include the contract's additional zero-shot benchmarks: ARC-e/c, PIQA, HellaSwag, and WinoGrande. Report parameter count and measured latency.|
|**18**|Ablations|Compensation and operator comparisons are not yet comprehensively evaluated.|Include OBS compensation versus plain removal, whether search rediscovers the fixed rule, and the sequential extension only if its prerequisite test passes.|
|**19**|Experimental reporting|Results need more comprehensive and reproducible reporting.|Report mean and spread across seeds, realized MACs, and optional LoRA recovery separately before and after recovery.|

## **Implementation phases**

|Phase|Focus|Items|
|---|---|---|
|1|Understand the existing implementation|1–4|
|2|Correct database architecture|5, 6, 7|
|3|Correct compression allocation and search|3, 4, 8, 9|
|4|Correct evaluation and baselines|10, 11, 13, 17|
|5|Validate and optimize|14, 15, 16|
|6|Complete experimental methodology|12, 18, 19|

