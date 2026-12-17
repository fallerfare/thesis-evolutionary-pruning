# When does SVD work better than pruning in a language model?

**Literature audit · 16 December 2026 · EvoHybrid-SLM**

**The strongest evidence for using SVD in attention and pruning in the MLP comes from LoRAP, Table 8.** The authors tried both approaches in each part of a Transformer. Their activation-weighted SVD gave better predictions in attention. Their channel pruning gave better predictions in the feed-forward network, which this thesis calls the MLP.

The distinction that matters for this thesis is **which pruning method they tested**. LoRAP ranks MLP channels using weights and activations. EvoHybrid-SLM uses Optimal Brain Surgeon (OBS), which also adjusts the surviving weights to compensate for what it removes. The papers reviewed here leave open whether that change and the thesis's version of SVD produce the same pattern on Qwen2.5-0.5B.

## 1. What did LoRAP actually compare?

Li, Tang and Zhang published [LoRAP at ICML 2024](https://proceedings.mlr.press/v235/li24bi.html). Their [section 4.3, Table 8](https://arxiv.org/html/2404.09695v1#S4.T8) reports a 50% compression setting separately for attention and the feed-forward network. The scores below are **perplexity**. A lower score means the model predicted the actual text better on average. Read across methods within the same part of the model.

| Part compressed | Method | WikiText-2 | Penn Treebank |
|---|---|---:|---:|
| Attention | Remove whole heads | 458.93 | 414.61 |
| Attention | Plain SVD | 345.16 | 778.82 |
| Attention | Plain SVD with LoRAP's parameter allocation | 76.54 | 196.32 |
| Attention | **Activation-weighted SVD** | **19.49** | **29.66** |
| MLP | Plain SVD | 14,554.00 | 19,269.28 |
| MLP | Activation-weighted SVD | 225.08 | 319.40 |
| MLP | **Channel pruning** | **32.64** | **61.51** |

Selected rows from Table 8. The other low-rank method, AFM, also trails channel pruning in the MLP and beats head pruning in attention on both datasets. The paper describes its main experiments on LLaMA-1 with 128-token evaluation segments. Table 8 identifies the sublayer and ratio but does not specify a checkpoint size in its caption. Its 50% label should not be read as a 50% reduction in whole-model counted MACs. [Experimental settings](https://arxiv.org/html/2404.09695v1#S4.SS1) and [parameter accounting](https://arxiv.org/html/2404.09695v1#A3.SS1).

**Why the word “weighted” matters.** On Penn Treebank, plain SVD in attention gave 778.82, worse than head pruning at 414.61. Changing how the same SVD method divided parameters between attention matrices brought perplexity down to 196.32. With activation weighting, it fell to 29.66. Even within one table, the answer changes with the version of SVD and how it spends its budget.

**What this establishes.** LoRAP directly tested the choice of method by sublayer at the reported setting. The paper labels its attention comparator as head pruning without establishing that it used the compensated group OBS procedure in this thesis. Its MLP method uses a different scoring rule. The table also gives no sequence of matched comparisons across the thesis's 10%, 20% and 30% whole-model budgets.

## 2. Why might the two parts favor different methods?

SVD replaces a weight matrix with two smaller matrices. It saves work when a small number of directions can reproduce much of the original transformation. LoRAP asked how many singular values it took to retain 80% of the original matrix energy. Fewer means the energy is more concentrated. [LoRAP Table 1 and Figure 4](https://arxiv.org/html/2404.09695v1#S3.T1).

| Original matrix | Share of singular values needed for 80% energy |
|---|---:|
| Attention query and key | 16.60% and 15.36% |
| Attention value and output | 43.90% and 45.53% |
| MLP gate, up and down | 53.42%, 54.49% and 63.72% |

The difference **within attention** matters. LoRAP could compress query and key aggressively and spend more parameters on value and output. It assigned 75% of the attention parameter budget to value and output together. EvoHybrid-SLM leaves key and value intact and gives query and output the same rank. One of LoRAP's easiest matrices to compress is therefore outside the thesis search. [LoRAP section 3.2](https://arxiv.org/html/2404.09695v1#S3.SS2) and [thesis cost formulas](../../src/evohybrid/contract.py#L300).

An MLP can have its matrix energy spread across many directions while some of its intermediate channels contribute little on typical inputs. Pruning can remove those channels and the matching rows and columns in all three projections. OBS further adjusts the surviving output weights to reduce the change in the block's output. This gives pruning a plausible advantage when a few channels are easy to replace. A singular-value plot alone cannot tell us which channels are replaceable or which model will predict unseen text better. [LoRAP section 3.3](https://arxiv.org/html/2404.09695v1#S3.SS3) and [DarwinLM section 3.2](https://arxiv.org/html/2502.07780v1#S3.SS2).

## 3. How much independent support is there?

**SPQ tested where to apply each method.** Yao and Gultepe compared SVD on attention, on MLPs and on both. At comparable weight memory, they report lower perplexity for attention-only SVD. They repeated the comparison with activation-based pruning, which favored MLPs. These are separate experiments. They support the placement of each method, but do not directly compare OBS and whitened SVD on the same block at the same cost. The final SPQ model also uses 8-bit quantization. Its memory savings cannot be interpreted as the same percentage of arithmetic saved. [SPQ, LREC 2026, sections 6.1–6.2, Figures 2–3](https://aclanthology.org/2026.lrec-1.489.pdf#page=5) and [sections 6.4–6.5](https://aclanthology.org/2026.lrec-1.489.pdf#page=6).

**A small model with grouped-query attention also tolerated MLP pruning better in one study.** On TinyLlama-1.1B, removing 25% of query heads left 95.3% of the parameters and raised WikiText-2 perplexity from 7.40 to 15.24. Removing 10% of MLP neurons left fewer parameters, 93.1%, yet perplexity rose only to 8.06. The authors used attention entropy and activation magnitude. The costs differed, and there was no SVD comparison. This supports a narrower claim about where that model tolerated pruning. [Structured Pruning of Small Language Models, Tables 6–7](https://ijasca.zuj.edu.jo/index.php/IJASCA/article/download/171/72#page=15).

Three other studies explain why the particular implementation and comparison matter.

| Study | What it contributes | What remains unanswered |
|---|---|---|
| [DarwinLM, section 3.2](https://arxiv.org/html/2502.07780v1#S3.SS2) | Applies second-order pruning to both attention heads and MLP channels. For grouped-query attention it keeps key and value projections intact. | A pruning-only search cannot tell us whether SVD would have been better in a given block. |
| [SVD-LLM, method](https://arxiv.org/html/2403.07378v1) | Uses input correlations to choose which directions to keep and also describes a later weight update. EvoHybrid-SLM uses the whitening step alone. | LoRAP's diagonal weighting and this whitening procedure can retain different directions at the same rank. LoRAP's scores cannot be transferred directly. |
| [SVD-LLM V2, Figure 3](https://aclanthology.org/2025.naacl-long.217.pdf#page=3) and [Table 5](https://aclanthology.org/2025.naacl-long.217.pdf#page=8) | On LLaMA-3 8B, compressing the query matrix by the same fraction caused more reconstruction loss in layer 27 than in layer 1. Its separate LLaMA-7B study reports lower whole-model perplexity than three pruning methods at four weight-memory budgets. | The first result shows variation with depth. The second compares complete systems. Neither identifies the better operator for an individual MLP. |

The search also found [Xu and Yu's Qwen study, version 3](https://arxiv.org/html/2611.35558v3), which includes Qwen2.5-0.5B and offers both pruned and low-rank MLPs. It trains replacements for 3,000 steps and searches under a latency budget. It does not offer the same choice of both operators in attention. It is relevant prior work on search over alternatives, with a different experimental question.

## 4. What does a fair comparison look like in EvoHybrid-SLM?

Take one Qwen2.5-0.5B attention block. Removing one of its 14 query heads leaves **1,720,320 counted MACs per token**. Keeping all heads and factorizing query and output at rank 416 costs **exactly the same**. Both keep key and value dense. The first option discards a head and compensates for it. The second approximates both matrices through narrower intermediate representations. This is the comparison we would need to identify which approach better preserves that block at that cost. [Cost and rank calculation](../../src/evohybrid/contract.py#L300), [OBS compensation](../../src/evohybrid/database.py#L65) and [whitening](../../src/evohybrid/database.py#L154).

### What the existing local measurements suggest

The [archived diagnostic](../audit/probes/out/probe_ch3_reaudit.json) records how closely each compressed block reproduced the original block's output. It used the first 16 windows of the **same calibration data** used to construct the candidates. These are in-sample observations from build `1c7c0d0286c3`. They do not measure held-out KL or perplexity.

| Attention cost equivalent to removing | Matched SVD rank | Blocks where SVD had lower local error |
|---|---:|---:|
| 1 head | 416 | 1 of 24 |
| 2 heads | 384 | 11 of 24 |
| 3 heads | 352 | 19 of 24 |
| 5 heads | 288 | 24 of 24 |

At the lightest attention compression, SVD rarely reproduced the block output more closely. At deeper levels it often did. For MLPs, SVD had lower local error in 0 of 24 blocks at each of the seven levels. The MLP costs can differ slightly because ranks must be integers. [Full breakdown and measurement conditions](../audit/chapter3_defensibility_reaudit_2026-12-14.md#L363).

These observations explain why the compression level is worth recording. They must stay separate from selection and validation. A smaller change inside one block can still lead to a larger change in the final prediction after the remaining layers process it.

### What the thesis can conclude

The [fixed rule](../../src/evohybrid/algorithm.py#L336) borrows the placement of the operators from LoRAP and SPQ. It uses the thesis's own operators, common compression levels and budget adjustment. Comparing hybrid search with this static rule changes both the choice of method and how much compression each block receives. An improvement would support the complete search procedure. It would leave the contribution of each individual switch unresolved.

The allocation maps answer a separate question. They show where the search chose SVD or OBS, how strongly it compressed the block and whether the choices recurred across seeds. A selection frequency describes the plans found. Claiming that a specific switch caused an improvement would require holding the rest of the plan fixed and measuring the effect of that switch. The current study can report its planned comparisons without making that claim.

## 5. Suggested wording for Chapter 2

> Li et al. (2024, Table 8) compared low-rank approximation and structured pruning separately in attention and feed-forward sublayers. At their reported 50% compression setting, activation-weighted SVD yielded lower perplexity than head pruning in attention, while channel pruning yielded lower perplexity than activation-weighted SVD in feed-forward sublayers. Yao and Gultepe (2026, Figures 2–3) observed a similar pattern when varying where each method was applied at comparable weight memory. These findings motivate a fixed attention-SVD and MLP-pruning baseline. Whether the same assignment remains effective with compensated OBS pruning and whitened SVD on Qwen2.5-0.5B under matched counted-MAC budgets remains an empirical question.

**Scope of this audit.** This was a targeted review of primary papers on sublayer comparisons, grouped-query pruning, second-order compensation, low-rank approximation and search over block replacements. I checked the cited tables and methods against the project implementation and archived measurements. I found no direct comparison in the reviewed papers that matched the thesis's operator pair, projection scope, model and budgets together. This finding does not establish that no such paper exists.
