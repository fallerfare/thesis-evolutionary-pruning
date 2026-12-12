# 05 · Whitened SVD operator

Referenced by the search as `svd`. Implementation: `database.whitened_svd_factors`,
`database.build_mlp_block`, `database.build_attention_block`.
**This is the operator with an unresolved symmetry problem (C53).** It is mathematically correct after the
2026-12-10 covariance fix; it is not yet an *equally strong* operator.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| C04 | SVD form | Truncation-aware low-rank factorisation: keep rank `r` of the whitened weight, `Ŵ = A B` | Keep | **LIT-A** | SVD-LLM §3.1, Theorem 3.2 and Corollary 3.3 (truncation loss equals the discarded singular values under whitening); verified in the local PDF | Decided | The operator and the database |
| C05 | Whitening | Cholesky `H_d = S Sᵀ`; SVD of `W S`; keep `r`; `Ŵ = U_r Σ_r V_rᵀ S⁻¹` | Keep | **LIT-A** | Same, plus SVD-LLM §3.1 Eq. (21)–(22). Whitening is what makes "truncate the smallest singular values" optimal for the reconstruction loss | Decided | — |
| C51 | Operator scope | `q`, `o` (attention) and `gate`, `up`, `down` (MLP); **K/V stay dense** | Keep | **LIT-B** | SVD-LLM compresses linear layers generally. The K/V exclusion is DarwinLM's GQA argument ("we avoid pruning the K and V matrices") applied to a different operator — a defensible composition, but *ours*, and it must be described as such | Decided | A wider SVD scope would make SVD strictly stronger and confuse the comparison; a narrower one would bias it |
| C52 | Factor scaling split | Code returns `A = UΣ`, `B = VᵀS⁻¹`; documents say `A = UΣ^{½}`, `B = Σ^{½}VᵀS⁻¹` | **Restore the √Σ split** and store `B` in fp32 if needed; or declare the code canonical and re-measure | **OWN-E** | Mathematically equivalent, numerically not: `A` carries `σ_max/σ_min`, `B` carries `cond(S⁻¹) = √cond(H)`, and `cond(H_o) ≈ 3.1e7` measured at L00. Both are stored in bf16. Harmless today (attention rung-2 KL 0.014) and a real risk at 40 % (`methodology_audit` §M8, §E.4) | Proposed (low risk) | Rebuild; attention SVD errors change in the last digits |
| C53 | Operator completeness | SVD is **SVD-LLM (W)**, the paper's own *ablation*: whitening only, no sequential parameter update. OBS is at full strength | **Close the asymmetry before freeze**: either implement SVD-Surgeon's training-free singular-value OBS repair, or run the bounding experiment (W) vs (W)+LoRA at one budget and report the gap | **UNSUPPORTED as "the SVD operator"** | SVD-LLM isolates (W) and it is materially worse than the full method in the paper's own Table 1. SVD-Surgeon is explicitly training-free: "a training-free method that brings the Optimal Brain Surgeon (OBS) framework to the singular-value basis … closed-form update of the retained singular values" (verified in the local PDF, abstract/introduction). So "we cannot afford the update" is **false**, and the defence collapses to "we chose not to implement it" | **Open** (blocking) | This is the single decision that decides whether "prune beats SVD" is a finding or an artefact of operator strength. Current evidence: MLP rung 1 KL 0.157 (prune) vs 0.621 (SVD) — exactly the kind of gap SVD-Surgeon claims to close |
| C54 | Parameter update inside the loop | None. No LoRA, no backprop, no sequential refit | Keep the training-free premise, **provided C53 is resolved on the same premise** | OWN | `AGENTS.md`: "No backprop, no fine-tuning in the loop". Defensible for cost (each fitness eval stays ≈1 s); indefensible as a reason to leave SVD crippled while OBS is compensated | Decided (conditional on C53) | If a training-based update entered the loop, DarwinLM's training-aware selection (out of scope) would be the honest comparator |
| C55 | Covariance for each matrix | Each matrix is whitened with the covariance of **its own input space**: `q`/`o` and `gate`/`up` are 896-wide but *different* spaces; `down` uses the intermediate space | Keep | **OWN-E** | The C1 bug: `gate`/`up` were whitened with the attention input. Measured `tr H[q_in] = 11.30` vs `tr H[gate_in] = 368.11`; rung-1 gate error 0.39 % against the wrong metric vs 4.26 % against the right one; block-output error 34.5 % vs a stored proxy of 1.0 %; counterfactual KL 1.663 → 0.622 (`methodology_audit` §E.4, §S3–S5) | Decided | The database. Rebuild if any input space changes |
| C56 | Residual identity | Whitened-SVD residual must equal `Σ_{i>r} σ_i² / Σ_i σ_i²` of the whitened matrix | Keep the test, **and** keep the covariance-space identity test that was added with C1 | **OWN-E** | The original test used the same `H` as the factorisation, which is why the wrong-space bug survived it; `tests/test_covariance_space.py` closes that class of error (`methodology_audit` §E.8) | Decided | — |
| C57 | `min_rank` | Config has `ladder.svd.min_rank: 8`; validation requires `≥1`; the rank solver clamps to `max(1, …)` and never reads it | Wire it or delete it | **ENG** (dead config) | `contract.py` rank clamp; `methodology_audit` §L1. A dead field in a config that a panel reads is a small credibility cost with zero benefit | Open (trivial) | Nothing numeric; a config-only change |
| C58 | Factor storage dtype | bf16 factors, bf16 payload | Keep at the recommended rungs; revisit only if 40 % is adopted | **ENG** | M8/C52's conditioning argument; disk is the binding resource (3.95 GB probe database) | Proposed | Rebuild and a disk increase (fp32 `B` ≈ +30 % of the SVD payload) |
| C59 | SVD's local error | The analytic whitened residual, plus (since the fix) the *executed* block-output error `proxy_error_block` | Keep both; the operator prior reads the executed one when present | **OWN-E** | The analytic residual is a lower bound on the block error only for the matrix it whitens; the executed number is the functional quantity. Measured drift: stored 1.0 % vs executed 34.5 % before the fix (`methodology_audit` §H1, §K.1) | Decided | The prior and any local-vs-global analysis |

## What the SVD arm must never be called

Not "the SVD operator" (it is one ablation of SVD-LLM), not "our SVD method" (no method is contributed), and
not SOTA (OBD-LLM and SVD-Surgeon are better and training-free). The honest sentence is:

> "Both operators are implemented in their strongest *training-free* form available at freeze time: OBS with
> closed-form compensation (DarwinLM), and whitened SVD either as SVD-LLM's (W) ablation — reported as such —
> or with SVD-Surgeon's training-free singular-value repair if C53 lands."

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | C55 fixed (four covariance spaces); DB rebuilt | `methodology_audit` §K.1 |
| 2026-12-12 | C53 promoted from "High issue" to a blocking open decision | `methodology_audit` §H2; SVD-LLM Table 1; SVD-Surgeon abstract (local PDFs) |
