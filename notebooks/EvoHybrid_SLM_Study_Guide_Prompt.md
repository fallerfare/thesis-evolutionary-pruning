Build an interactive HTML study guide for my undergraduate thesis notebook:

`notebooks/EvoHybrid_SLM_Study_Guide.ipynb`

I’m an undergraduate with minimal linear algebra background. I want to understand the ideas deeply enough to work through a small example by hand, explain why each step works, and teach it to another beginner. Assume I’m comfortable with basic arithmetic and algebra. Introduce everything else when I need it.

Read the notebook’s Markdown and code cells, its verification ledger, and the repository’s AGENTS.md before building. Follow the notebook from Chapter 0 through Chapter 14 and the appendix. Use the notebook as the primary teaching source and consult the repository code and tests when checking implementation claims. Use AGENTS.md as the authority for methodology, the code and tests for implementation behavior, and the verification ledger and recorded artifacts for claims about completed runs. If these sources disagree, identify the discrepancy and cite both sources. Distinguish a check the ledger records from a check you independently reproduced. Keep the thesis design contract intact. Label toy calculations, repository behavior, recorded experimental results, and unverified or deferred work clearly. Give each chapter the matching notebook number and title, link to the local notebook file, and include a heading or anchor readers can search for. Use repo-relative file and function references to trace key ideas into code.

## How to teach each concept

Start with a concrete question. Explain the intuition in plain language, then work through a tiny numerical example before giving the general equation. Define every symbol on first use, show the dimensions of vectors and matrices, and explain why the operations fit together. Show intermediate arithmetic so I can reproduce the result on paper. When a derivation needs several steps, show what changes at each step and why. Keep deeper derivations expandable so I can revisit them after the first pass.

Build up from vectors, dot products, rows and columns, matrix multiplication, transpose, and norms to rank, SVD, covariance or the activation Gram matrix used in the notebook, positive definiteness, Cholesky, conditioning, damping, and least squares. Introduce logarithms and probability distributions before KL divergence and perplexity. Reuse one tiny linear layer and activation set across the matrix, activation, OBS, and SVD labs where the dimensions fit. Introduce separate toy examples for transformer structure, MACs, search, and token probabilities when they clarify the concept.

Connect that math to Qwen’s attention and gated MLP, calibration, OBS group pruning, whitened SVD, the hybrid candidate database, counted MACs, evolutionary search, KL fitness, reconstruction, baselines, and final evaluation. Give the hardest ideas the most room. In particular, explain:

- Why OBS changes the surviving weights after deleting a group, and how that compensation relates to least squares.
- Why an MLP channel affects three matrices, and why pruning an attention query head affects `q` and `o` while retaining `k` and `v` and preserving the query-to-KV mapping.
- What multiplying by the Cholesky factor does to the reconstruction objective, how truncated SVD solves that transformed problem, and how the retained factors map back.
- Why a rung, a rank, a block-level MAC reduction, and a whole-model MAC reduction are different quantities. Include the fixed `lm_head` in the whole-model accounting and distinguish counted MACs from measured latency.
- Why local reconstruction error is useful for understanding a candidate, how teacher-to-student KL serves as search fitness, and why final test KL and perplexity use separate data on the same test windows.
- What the recorded experiments establish and which thesis questions still need evidence. Preserve the notebook’s distinctions among calibration, diagnostics, search fitness, and final testing.

## Interactive labs

Every lab should start with a worked preset. Let me change individual numbers, apply a scale factor where it makes sense, and switch among meaningful presets. Recompute the answer from the inputs and show the substituted equation, intermediate values, final result, and a sentence interpreting what changed. Update the visual and the numbers together. Use practical controls for each lab. Apply scaling only where it illustrates the math. Include reset buttons and handle invalid, singular, and near-singular inputs with an explanation. Display rounded values for readability while keeping full precision in the calculations.

1. **Matrix playground.** Edit a small weight matrix and input vector. Highlight each row and input entry as their products contribute to the output. Show the shapes and the expanded dot products.
2. **Activation statistics and damping.** Change the scale and correlation of two activation features. Show the points, the resulting Gram matrix, and what happens to conditioning and Cholesky as the features become nearly dependent. Let me change damping and see how the diagonal and factorization respond.
3. **OBS pruning lab.** Choose a group to remove from a tiny layer. Compare original output, plain removal, and compensated removal on the same activations. Show true joint group saliency, the update to surviving weights, and the resulting error. Identify whether the displayed error uses raw activations or the damped objective, and compare methods under the same metric. Include a guided preset small enough to check by hand.
4. **SVD rank lab.** Change rank and the activation distribution. Compare ordinary and whitened truncation using the same activation-weighted error metric. Show the singular values, reconstructed matrix, factor shapes, discarded singular-value energy of the whitened matrix, and actual factor MACs. Show how discarded energy matches the damped weighted squared error, and label any separately displayed error on raw activations.
5. **Transformer and MAC lab.** Let me toggle a toy query head or MLP channel and highlight the affected slices. Add a budget calculator that switches between toy dimensions and the notebook’s Qwen counts. Show what the requested whole-model reduction requires from the searched blocks, what actual candidate costs achieve, and whether the allocation fits the hard cap. When illustrating the repository search, show its configured lower bound separately and explain how the two-sided band affects acceptance.
6. **Evolution sandbox.** Give me a small database of attention and MLP candidates. Let me choose operators and rungs, set a budget and seed, and step through a same-rung operator switch, a within-type level swap, and one generation of elitist selection. Show the actual integer MAC cost before and after each mutation, including same-rung operator switches and within-type swaps. Explain any rejected proposals, and make a reset with the same seed and settings replay the same sequence. If the demo uses summed local errors, label that score as a toy proxy and explain where the real pipeline uses held-out KL.
7. **KL and perplexity lab.** Let me edit tiny teacher and student logits and pick the observed token. Show softmax, per-class contributions to teacher-to-student KL, total KL, and perplexity from the probability assigned to the observed token. Include a multi-token preset that shows mean per-token KL and perplexity computed by exponentiating mean observed-token negative log likelihood. Use numerically stable log-softmax and explain how invalid inputs are handled.

## Practice and teach-back

Use games to test understanding. Give hints in stages, allow retries, and explain the reasoning after each answer.

- **Predict, then reveal.** Ask me what will happen before showing the calculation. Include cases where correlated activations, rounding to valid ranks, or the fixed `lm_head` make the answer surprising.
- **Budget challenge.** Give me a MAC cap and several candidate allocations. Let me build a valid allocation and then improve its score. Explain both feasibility and quality.
- **Find the mistake.** Give me plausible errors to diagnose, such as reversing the KL arguments, counting an embedding lookup as a projection, pruning K/V, or treating search-set KL as final test performance.
- **Teach it back.** End each chapter with a 60-second explanation prompt, a worked model answer I can reveal, and a short list of points a good explanation should cover. Finish with a mock thesis defense and a short lesson I could teach to a classmate using one live demo.

## Deliverable and checks

Save one self-contained file at `notebooks/EvoHybrid_SLM_Study_Guide.html`. Use embedded HTML, CSS, and JavaScript so I can open it directly in a browser without internet access, a server, Python, or a model download. Keep the notebook unchanged. Include a searchable glossary, a chapter table of contents, keyboard-accessible controls, and readable layouts on desktop and phone.

Build the chapter outline and map the labs to relevant chapters before implementing. Reuse each lab through chapter links where appropriate. Keep the first pass short and put longer derivations behind expandable controls. Prefer deterministic, hand-checkable presets and compute displayed values from the same inputs used by the visuals.

Open the finished file directly in a browser and check it offline. Verify the table of contents, glossary search, keyboard navigation, and a narrow phone viewport. For each lab, change an input, verify the output and visual update together, reset to the preset, and compare a hand-computable result against its displayed equation. Check singular and nearly singular activation presets, invalid inputs, an allocation exactly at the MAC cap and one just above it, seeded evolution replay, and identical teacher and student logits giving zero KL within numerical tolerance. Verify the Qwen MAC totals against AGENTS.md and confirm that the notebook is unchanged.

In your handoff, give the HTML file path and summarize the checks actually performed, including any remaining limitations. If a browser check is unavailable, identify which checks remain unverified and complete the available calculation and static checks.
