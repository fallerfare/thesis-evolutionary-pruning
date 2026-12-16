# Appendix 3.A — Protocol of the calibration error-stability assessment

This appendix specifies the measurement whose outcome is reported in Chapter 4. It records only the
construction; no result of the assessment appears here. Every value below is the value the archived
run used (probe `probe_19_cov_stability_256`, config `configs/qwen05_probe.json`), so the measurement
can be repeated without reading the implementation.

| Component | Specification |
|---|---|
| Model and precision | Qwen2.5-0.5B at pinned revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Checkpoint loaded in bf16; activations cast to float32 for accumulation; damping, Cholesky factorization, singular-value decomposition and saliency computed in float64. |
| Calibration text | WikiText-2 raw train text, Qwen2.5 tokenizer, no filtering, cut into non-overlapping 512-token windows and permuted once with a recorded seed (`split_seed = 0`). The covariance split is the prefix of that permutation; the assessed sample sizes are `n ∈ {8, 16, 32, 64, 128, 256}` windows (4,096–131,072 tokens). |
| Nesting | Successive subsets are prefixes of the same permutation, so the 128-window set is contained in the 256-window set. The containment is asserted before measurement (equality of the stored window indices and their checksums); the run aborts rather than report a non-nested comparison. |
| Covariance estimation | One dense forward pass over the n windows. A hook at each projection's input accumulates the unnormalised Gram matrix **H = Σ_t x_t x_tᵀ** in float32, summed over every token of the n windows: no mean subtraction and no division by the token count. Four input spaces per layer — `layer_input` (input of q), `mlp_input` (input of gate and up, one space shared by both), `o_input` (input of o), `intermediate` (input of down). |
| Numerical handling | Damping: **H_d = H + λ·I** with λ = 0.01 × mean(diag H) (1 % of the mean diagonal). Cholesky factorization by the LAPACK `cholesky_ex` routine, whose status flag is recorded rather than raised as an exception; the inverse is formed only for the OBS saliency. Conditioning number reported by eigendecomposition for spaces at most 1,024 wide (the three 896-wide spaces); not computed for the 4,864-wide MLP spaces. |
| Matrices and probe positions | Layers 0, 11 and 23 (first, mid-stack, final). One matrix stands for each space: `down_proj` (`intermediate`), `gate_proj` (`mlp_input`; the compression fraction is shared with `up_proj`), `q_proj` (`layer_input`), `o_proj` (`o_input`). Probe compression fixed at the second MLP ladder rung (960 of 4,864 intermediate channels, 30 groups of 32) and the third attention ladder rung (three of 14 query heads). |
| Whitening and rank | Cholesky factor S with H_d = S Sᵀ. Singular values of **W·S**, with W in float64. Rank solved from the compression fraction f by `r = ⌊(1 − f)·mn/(m+n)⌋`, with f = 960/4,864 = 0.19737 for the two MLP spaces and f = 3·64/896 = 0.21429 for the two attention spaces; realized ranks 607 (`down_proj`, `gate_proj`) and 352 (`q_proj`, `o_proj`). |
| Sensitivity measure | Residual at sample size n: `E(n) = ‖σ_{r+1:}‖₂ / ‖σ‖₂`, the discarded singular-value tail over the full whitened spectrum (not over the retained part). Reported change between two sizes: `|E(n₂) − E(n₁)| / E(n₂)`, i.e. a percentage of the larger-sample estimate. Doubling pairs are 8→16, 16→32, 32→64, 64→128 and 128→256. |
| Supplementary diagnostics | OBS selection overlap: Jaccard index of the removed group sets (`intermediate`) and removed head sets (`layer_input`) against the 128- and 256-window estimates. Covariance conditioning and Cholesky status per size, as above. Relative Frobenius change of H on doubling, recorded in the probe output. |
| Criterion | Residual change below 3 % on the 128→256 doubling, applied per matrix/input-space pair. The 3 % figure is the calibration-sensitivity bound reported by SVD-LLM (Wang et al., 2024) for final performance, applied here to the reconstruction residual. |

**What this protocol does and does not establish.** It measures the stability of the compression error
of the representation the database stores, under a strictly increasing calibration sample drawn from
fixed text; only the sample size varies between the two estimates it compares, so a change in the
residual is attributable to that size. It does not establish convergence of the covariance, an upper
bound on the reconstruction error itself, or any effect on model-level KL or perplexity, which are
measured on separate splits in Chapter 4 and are the only quantities on which the comparison is made.
