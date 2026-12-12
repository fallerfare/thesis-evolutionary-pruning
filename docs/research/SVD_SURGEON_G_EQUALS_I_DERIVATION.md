# SVD-Surgeon under `G = I`: derivation and numerical verification

**Status:** research note, no contract or decision document changed.
**Date:** 2026-12-12. **Model of record:** none (the verification is a 64×48 synthetic matrix;
the model-level consequences are analytical).
**Purpose:** supply a citable derivation for the statement used to close C53's first branch —
*"SVD-Surgeon's singular-value repair is identically zero under the contract's curvature"* —
and state precisely what that statement does and does not establish.

Probe: `docs/research/probes/probe_svd_surgeon_gi_v2.py` (no model, no GPU, ~20 s).
Companion assessment: `docs/research/SVD_SURGEON_COMPATIBILITY_ASSESSMENT.md` §4.1, §8.

---

## 1. Setup

The contract fixes the curvature of both operators to the Hessian of the **layer-wise
reconstruction** objective with output-space metric `G = I` (`CONTRACT.md` §IV.B;
`src/evohybrid/database.py`, `obs_group_snapshots`). For a linear map `W ∈ R^{m×n}` with
input covariance `H_x = XXᵀ`:

$$L(W) = \tfrac12\,\mathrm{tr}\!\left((W-\widehat W)\,H_x\,(W-\widehat W)^{\top}\right),
\qquad \mathcal H_W = I_m \otimes H_x . \tag{1}$$

SVD-Surgeon does not use (1). It starts from a quadratic model of the **task loss** and
compresses by setting singular values to zero, giving a `λ×λ` problem in the singular-value
basis (`SS-2`–`SS-6` of the companion assessment). The object that decides whether it has any
work to do is the projected curvature

$$\widetilde H_{pq} = \sum_{i,j,k,l} U_{ip}V_{jp}\,\mathcal H_{ij,kl}\,U_{kq}V_{lq} . \tag{2}$$

## 2. Derivation

Our operator is the **whitened** SVD of SVD-LLM: with `H_x = S Sᵀ` (Cholesky),
`W S = U Σ Ṽᵀ`, `W = U Σ Vᵀ` where the right singular vectors of `W` are

$$v_p = S^{-\top}\tilde v_p . \tag{3}$$

Substituting (1) into (2) factors the double sum:

$$\widetilde H_{pq}
= \underbrace{\Big(\sum_i u_{ip}u_{iq}\Big)}_{u_p^{\top}u_q}\;
  \underbrace{\Big(\sum_{j,l} v_{jp}(H_x)_{jl} v_{lq}\Big)}_{v_p^{\top}H_x v_q} . \tag{4}$$

Two facts, in order:

1. `U` is orthonormal because it comes from `torch.linalg.svd`, so `u_pᵀu_q = δ_pq`.
   **The matrix is diagonal.**
2. Apply (3) to the second factor:
   $$v_p^{\top}H_x v_q = \tilde v_p^{\top} S^{-1} H_x S^{-\top}\tilde v_q
   = \tilde v_p^{\top}\tilde v_q = \delta_{pq}, \tag{5}$$
   because `S^{-1}H_xS^{-ᵀ} = I` by construction of the Cholesky factor. **The diagonal is 1.**

Therefore

$$\boxed{\;\widetilde H = I_\lambda\;} \tag{6}$$

and the two quantities SVD-Surgeon exists to compute collapse:

- Compensation (SS-5): `δσ_S = H̃_SS⁻¹ H̃_SC σ_C = I⁻¹ · 0 · σ_C = 0`.
- Saliency (SS-6): `ΔL_i = σ_i² / 2[H̃⁻¹]_ii = σ_i²/2`, which is SVD-LLM's Theorem 3.2
  re-derived from the OBS direction: truncating the smallest whitened singular values is
  optimal, so the (S) variant of SVD-Surgeon re-selects the same set the code already keeps.

**Scope of the derivation.** Equation (6) is a statement about the pair (whitened host,
`G = I`). Nothing in it depends on the data, the model, or the compression ratio.

## 3. Numerical verification

Output of `probe_svd_surgeon_gi_v2.py` re-run on 2026-12-12 (values identical to those
recorded in the companion assessment §4.1; `64×48` matrix, realistic ill-conditioned `H_x`):

```
rank 48  cond(Hx) 9.95e+05  ||U^T U - I|| 2.33e-15
closed-form diag: mean 1.000000  spread 4.44e-15   (whitening forces ~1)
(b) Taylor check: predicted 1.242665119488e-06  actual 1.242665119488e-06  rel err 3.02e-14
(a) finite-difference off-diagonal mass ||H~_off||_F/||H~||_F = 8.940e-14
(c) G=I update: ||dSigma|| / ||sigma_S|| = 6.717e-16
(d) with output-side curvature: ||dSigma||/||sigma_S|| = 4.128e-03
```

What each line establishes:

| Line | Claim tested | Result |
|---|---|---|
| `diag mean / spread` | (6), first factor: `H̃` is diagonal with unit entries | `1.000000 ± 4.4e-15` |
| `(b) Taylor check` | (6) is the true curvature, not an algebraic slip: the closed-form `H̃` predicts the measured loss change | rel. err `3.0e-14` |
| `(a) off-diagonal mass` | the off-diagonal block is absent, by finite differences that never use the closed form | `8.9e-14` (machine zero) |
| `(c) G=I update` | (SS-5) evaluated at `H̃ = I` | `6.7e-16` — the repair is zero |
| `(d) control` | the same code path is not silently returning zero: add output-side curvature and the update becomes non-zero | `4.1e-03` |

The control is the load-bearing line. Without it, `(c) = 0` would be indistinguishable from a
bug. With it, `(c) = 0` is a property of `G = I`.

## 4. Why this is a fairness argument, not an excuse

The asymmetry the audit worried about — *OBS is compensated, SVD is not* — is not an
implementation gap:

| | Constraint class | Is the shared metric diagonal in this basis? | Repair |
|---|---|---|---|
| OBS structured prune | fixed set of channels / heads | **no** | non-zero, and measured to matter: 0.158 KL compensated vs 0.327 uncompensated at 9.87 % MLP reduction (`methodology_audit` §S7) |
| Whitened low-rank truncation | rank `r` in the whitened singular basis | **yes** (6) | zero, and provably so |

Both operators are metric-optimal *within their own constraint class*. "SVD has no
compensation step" is the statement that whitening has already diagonalised the metric; it is
not a missing feature.

### A duality worth stating (new deduction, not previously recorded)

Under a **non-whitened** host `W = UΣVᵀ` with `V` not `H`-normalised, (5) fails, so
`H̃ ≠ I` and (SS-5) is non-trivial. But SVD-LLM's Theorem 3.2 — *the truncation loss equals the
discarded singular values, so truncating the smallest is optimal* — also fails in that host.
The two properties are therefore mutually exclusive: **every host in which SVD-Surgeon has
work to do is a host in which the truncation decision it is repairing is no longer
metric-optimal.** Adopting whitening gets optimality and makes the repair vacuous; dropping it
gives the repair something to do while giving up optimality. In neither regime is the repair a
net addition.

Status of this paragraph: deduction from (4)–(5) and SVD-LLM §3.1; not separately probe-tested.
The `(d)` control is consistent with it (non-I curvature ⇒ non-zero update) but does not
establish the optimality half.

## 5. What this does **not** establish

1. It does not say SVD-Surgeon is ineffective. It is effective when the curvature is not the
   reconstruction curvature, which is exactly the regime `CONTRACT.md` §IV.B excludes
   (gradient/K-FAC curvature). The paper's own gains grow with compression on task-loss
   curvature and are consistent with that reading.
2. It says nothing about **model-level** outcomes. It is a statement about the optimality of
   the local repair under the contract's own metric; the empirical prune-vs-SVD comparison
   (`docs/audit/probes/out/probe_22_operator_local_errors.json`,
   `outputs/results/operator_ladder_sweep.csv`) is independent evidence and must be read on
   its own.
3. It does not transfer to the `G ≠ I` ablations in §10 of the companion assessment, where
   `H̃` is a genuine Fisher estimate and both arms (SVD and OBS) must change together.

## 6. Consequence for C53

C53's current rationale ends: *"So 'we cannot afford the update' is false, and the defence
collapses to 'we chose not to implement it'."* That sentence was written before this
derivation. It is now superseded: the correct statement is not **"we chose not to"** but
**"the step is identically zero under the metric the contract fixes"** (§2), verified to
`6.7e-16` with a control (§3). The residual objection C53 legitimately raises — that whitened
truncation is a different *constraint class* from compensated channel removal, and class
strength is not implementation completeness — survives and should be the wording that replaces
it.
