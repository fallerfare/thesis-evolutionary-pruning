# 05 · Whitened SVD operator

Referenced by the search as `svd`. Implementation: `database.whitened_svd_factors`,
`database.build_mlp_block`, `database.build_attention_block`.
**C53 closed 2026-12-12: there is no missing training-free step.** Under the contract's `G = I` the whitened
basis diagonalises the metric, so truncation is the metric-optimal member of its class and SVD-Surgeon's repair
is identically zero (`docs/research/SVD_SURGEON_G_EQUALS_I_DERIVATION.md`). The residual difference from OBS is
a property of the constraint class, not a gap in implementation completeness.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| C04 | SVD form | Truncation-aware low-rank factorisation: keep rank `r` of the whitened weight, `Ŵ = A B` | Keep | **LIT-A** | SVD-LLM §3.1, Theorem 3.2 and Corollary 3.3 (truncation loss equals the discarded singular values under whitening); verified in the local PDF | Decided | The operator and the database |
| C05 | Whitening | Cholesky `H_d = S Sᵀ`; SVD of `W S`; keep `r`; `Ŵ = U_r Σ_r V_rᵀ S⁻¹` | Keep | **LIT-A** | Same, plus SVD-LLM §3.1 Eq. (21)–(22). Whitening is what makes "truncate the smallest singular values" optimal for the reconstruction loss | Decided | — |
| C51 | Operator scope | `q`, `o` (attention) and `gate`, `up`, `down` (MLP); **K/V stay dense** | Keep | **LIT-B** | SVD-LLM compresses linear layers generally. The K/V exclusion is DarwinLM's GQA argument ("we avoid pruning the K and V matrices") applied to a different operator — a defensible composition, but *ours*, and it must be described as such | Decided | A wider SVD scope would make SVD strictly stronger and confuse the comparison; a narrower one would bias it |
| C52 | Factor scaling split | Code returns `A = UΣ`, `B = VᵀS⁻¹`; documents say `A = UΣ^{½}`, `B = Σ^{½}VᵀS⁻¹` | **Restore the √Σ split** and store `B` in fp32 if needed; or declare the code canonical and re-measure | **OWN-E** | Mathematically equivalent, numerically not: `A` carries `σ_max/σ_min`, `B` carries `cond(S⁻¹) = √cond(H)`, and `cond(H_o) ≈ 3.1e7` measured at L00. Both are stored in bf16. Harmless today (attention rung-2 KL 0.014) and a real risk at 40 % (`methodology_audit` §M8, §E.4) | Proposed (low risk) | Rebuild; attention SVD errors change in the last digits |
| C53 | Operator completeness | SVD is **SVD-LLM (W)**, the paper's own *ablation*: whitening only, no sequential parameter update. OBS carries closed-form compensation | **Closed 2026-12-12 — no training-free repair exists to add.** Under `G = I` the projected curvature is the identity and `δσ_S = I⁻¹·0·σ_C = 0` | **Decided** (was UNSUPPORTED) | SVD-Surgeon is a no-op *in this metric*, not an unimplemented feature: `H̃ = I` follows from `U` orthonormal and `v_pᵀH_x v_q = δ_pq` (whitening), verified to 4.4e-15 with a non-zero 4.1e-3 control once output-side curvature is added (`SVD_SURGEON_G_EQUALS_I_DERIVATION.md`; probe `probe_svd_surgeon_gi_v2.py`). The earlier defence ("we chose not to implement it") is superseded, as is "we cannot afford the update". The (W)+LoRA bound cannot substitute: `CONTRACT` §V excludes fine-tuning after compression, and a bound on another model at another ratio would not be a bound here | Decided | No code change. Prose may not call SVD "full-strength" outside the training-free class, and C54 is no longer conditional |
| C54 | Parameter update inside the loop | None. No LoRA, no backprop, no sequential refit | Keep the training-free premise (unconditional: C53 is closed on the same premise) | OWN | `AGENTS.md`: "No backprop, no fine-tuning in the loop". Defensible for cost (each fitness eval stays ≈1 s), and no longer a fairness asymmetry: there is no training-free step being withheld from either operator (C53). A training-based update inside the loop would make DarwinLM's training-aware selection the honest comparator, which is out of scope | Decided (2026-12-12; C53) | If a training-based update entered the loop, the comparison would change class entirely |
| C55 | Covariance for each matrix | Each matrix is whitened with the covariance of **its own input space**: `q`/`o` and `gate`/`up` are 896-wide but *different* spaces; `down` uses the intermediate space | Keep | **OWN-E** | The C1 bug: `gate`/`up` were whitened with the attention input. Measured `tr H[q_in] = 11.30` vs `tr H[gate_in] = 368.11`; rung-1 gate error 0.39 % against the wrong metric vs 4.26 % against the right one; block-output error 34.5 % vs a stored proxy of 1.0 %; counterfactual KL 1.663 → 0.622 (`methodology_audit` §E.4, §S3–S5) | Decided | The database. Rebuild if any input space changes |
| C56 | Residual identity | Whitened-SVD residual must equal `Σ_{i>r} σ_i² / Σ_i σ_i²` of the whitened matrix | Keep the test, **and** keep the covariance-space identity test that was added with C1 | **OWN-E** | The original test used the same `H` as the factorisation, which is why the wrong-space bug survived it; `tests/test_covariance_space.py` closes that class of error (`methodology_audit` §E.8) | Decided | — |
| C57 | `min_rank` | Config has `ladder.svd.min_rank: 8`; validation requires `≥1`; the rank solver clamps to `max(1, …)` and never reads it | Wire it or delete it | **ENG** (dead config) | `contract.py` rank clamp; `methodology_audit` §L1. A dead field in a config that a panel reads is a small credibility cost with zero benefit | Open (trivial) | Nothing numeric; a config-only change |
| C58 | Factor storage dtype | bf16 factors, bf16 payload | Keep at the recommended rungs; revisit only if 40 % is adopted | **ENG** | M8/C52's conditioning argument; disk is the binding resource (3.95 GB probe database) | Proposed | Rebuild and a disk increase (fp32 `B` ≈ +30 % of the SVD payload) |
| C59 | SVD's local error | The analytic whitened residual, plus the *executed* block-output error `proxy_error_block` | Keep both **as diagnostics only** — nothing in the search reads either (`algorithm._operator_for` takes a declared rule; audit F-a) | **OWN-E** | The analytic residual is a lower bound on the block error only for the matrix it whitens, and it is not comparable across operators: it ranks SVD 24/24 at every rung of both block types while model KL has prune winning every MLP rung by 2.5–4× (`probe_22`). The executed number is the functional quantity and is what localised the C1 bug, but it mis-ranks the operators at attention rung 2, so it is a description of one block, never a comparator | Decided | Diagnostics and implementation verification only |

## What the SVD arm must never be called

Not "the SVD operator" (it is one variant of SVD-LLM), not "our SVD method" (no method is contributed), and
not SOTA (OBD-LLM and SVD-Surgeon are better and training-free). The honest sentence is:

> "Both operators are implemented in their strongest *training-free* form available at freeze time: OBS with
> closed-form compensation (DarwinLM), and whitened SVD as SVD-LLM's (W) variant — which under the shared
> `G = I` objective is the metric-optimal member of its class, so no training-free step is missing (C53,
> closed 2026-12-12). The residual difference is one of constraint class: a coordinate subspace with
> compensation versus a rank-`r` subspace."

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | C55 fixed (four covariance spaces); DB rebuilt | `methodology_audit` §K.1 |
| 2026-12-12 | C53 closed: no training-free repair exists under `G = I`; (W)+LoRA bound excluded by `CONTRACT` §V. C54 made unconditional; C59 restricted to diagnostics (F-a); the "ablation" and "75×/94×" framings withdrawn | `SVD_SURGEON_G_EQUALS_I_DERIVATION.md` (probe reproduced: `H̃ = I` to 4.4e-15, `δσ_S` 6.7e-16, control 4.1e-3); `probe_22`, `probe_23`, `probe_24`; commit `f881758` |
