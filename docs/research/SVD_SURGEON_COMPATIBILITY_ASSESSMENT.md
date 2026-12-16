# SVD-Surgeon Compatibility Assessment for EvoHybrid-SLM

**Status:** research assessment, no code changed. **Date:** 2026-12-10.
**Scope:** can SVD-Surgeon replace the whitening-only SVD operator in EvoHybrid-SLM without changing
the thesis methodology?

Every claim below carries a tag:

| Tag | Meaning |
| --- | --- |
| **[P]** | Verified directly from the source paper (section/equation cited) |
| **[C]** | Verified from this repository's source code (`path:line`) |
| **[D]** | Mathematical deduction performed here; derivation shown |
| **[M]** | Measured by a probe run for this assessment (`docs/research/probes/`) |
| **[U]** | Unverified assumption that needs an experiment |

The probe is `docs/research/probes/probe_svd_surgeon_gi_v2.py` (runs in ~20 s, no model, no GPU needed).

---

## 1. Executive Summary

**SVD-Surgeon cannot improve the SVD operator inside the current contract, and this is a theorem, not an
implementation detail.** SVD-Surgeon is OBS applied to singular values, with the curvature taken from the
**empirical Fisher of the model loss** [P §3.4, Eq. 12]. Our contract fixes `G = I`: the curvature for both
operators is the Hessian of the *layer-wise reconstruction* objective, `H = XXᵀ` [C `contract.py`,
`database.py:45-50`]. Under that objective the weight Hessian of a linear layer is exactly `I_m ⊗ H`, and
its projection into the singular-value basis is the **identity matrix**; therefore (i) the OBS saliency in
that basis is `σ_i²` and (ii) SVD-Surgeon's compensation is **identically zero**.

Measured confirmation (probe, whitened SVD-LLM decomposition, `cond(H_x) = 10⁶`):

```
closed-form H~ = I: diag mean 1.000000, spread 4.4e-15
finite-difference off-diagonal mass  ||H~_off||_F / ||H~||_F = 8.9e-14
SVD-Surgeon Eq. (15) update under G=I:  ||dSigma|| / ||sigma_S|| = 6.7e-16   (zero)
control, with output-side curvature added: ||dSigma|| / ||sigma_S|| = 4.1e-03  (non-zero)
```

So "replace whitening-only SVD with SVD-Surgeon" is, under the current contract, **a no-op that costs
hours of gradient collection**. SVD-Surgeon's real gains in the paper (up to 95% perplexity reduction on
OPT-6.7B at ratio 0.7 [P Table 1]) come from the loss curvature that `G = I` deliberately excludes.

**Consequences for the audit's fairness concern.** The asymmetry you were worried about ("OBS gets
compensation, SVD does not") is not a fairness defect: under the shared `G = I` metric, whitened truncation
*is* the compensated solution (the surviving singular values are decoupled, so there is nothing to trade),
while OBS compensation is non-zero because channel removal is *not* diagonal in that metric. Both operators
are then metric-optimal **within their own structural constraint class**. This is a much stronger defence
than adding a compensation step to SVD, and it should replace the current hand-waving.

**Recommendation: B** — retain whitening-only SVD as the primary operator, document the identity above as
the justification, and keep SVD-Surgeon strictly as a *secondary, contract-relaxing* ablation, run only in
a matched pair with loss-curvature OBS if the adviser ever approves relaxing `G = I`.

---

## 2. SVD-LLM Whitening-Only: Current Formulation

### 2.1 What the paper specifies [P]

SVD-LLM (Wang, Zheng, Wan, Zhang; ICLR 2025; arXiv:2403.07378) minimises the layer reconstruction loss

$$\min_{\widehat W}\ \lVert WX-\widehat W X\rVert_F^2 \tag{LLM-1}$$

with `H = XXᵀ = SSᵀ` (Cholesky), the whitened weight `W S = U Σ Ṽᵀ`, and

$$\widehat W = U_r\,\Sigma_r\,\widetilde V_r^{\top}S^{-1}. \tag{LLM-2}$$

Theorem 3.2 / Corollary 3.3 [P §3.1] prove that the loss of truncating component *i* equals `σ_i`, so
truncating the smallest singular values is optimal. SVD-LLM also introduces a sequential LoRA update
[P §3.2, Eq. 7]; the paper explicitly isolates the whitening-only variant as **SVD-LLM (W)** for comparison
against non-fine-tuned baselines [P §4.1, Tables 1–3].

### 2.2 What this repository implements [C]

`database.py:143-148` returns `A = U Σ` and `B = Ṽᵀ S⁻¹` (all scaling in `A`, mathematically equivalent to
the `Σ^{1/2}` split the documents describe — see the methodology audit, issue M8). `payload()` slices
`A[:, :rank]`, `B[:rank]`, so **one stored decomposition serves every rank** [C `database.py:626-631`].

### 2.3 Two facts that matter for this assessment

1. Whitening forces the *whitened* directions to be unit-norm in the `H` metric: with
   `v_p = S^{-ᵀ}ṽ_p`, we get `v_pᵀ H v_p = ṽ_pᵀ S^{-1} H S^{-ᵀ} ṽ_p = ṽ_pᵀ ṽ_p = 1` **[D]**. This is why
   Theorem 3.2 holds, and it is also why SVD-Surgeon degenerates (Section 4).
2. `U` is orthonormal by construction; `V` is not (it absorbs `S⁻¹`). SVD-Surgeon is explicitly designed
   not to require orthonormality [P §3.7].

---

## 3. SVD-Surgeon: Mathematical Derivation

Reconstructed from [P §3.1–3.6] in the paper's own notation, with `W ∈ R^{m×n}`, `λ = min(m,n)`.

### 3.1 Objective

SVD-Surgeon does **not** use `(LLM-1)`. It starts from a second-order Taylor model of the **model loss**
`L` at a trained minimum, `g ≈ 0`:

$$\Delta L \approx \tfrac12\,\delta^{\top}\mathcal H\,\delta ,
\qquad \mathcal H_{ij,kl}=\frac{\partial^2 L}{\partial W_{ij}\,\partial W_{kl}} \tag{SS-1}$$

[P Eq. 1–2]. This is the same starting point as OBS, but the Hessian is the **task-loss** Hessian, not a
reconstruction Hessian.

### 3.2 Reduction to singular values

Write `W = Σ_i σ_i u_i v_iᵀ = U Σ Vᵀ` with `U`, `V` **not** assumed orthonormal [P Eq. 3]; compression sets
`σ_C = 0` for a discarded set `C`, keeping `σ_S`. Perturbing only the singular values
(`δ = U diag(δσ) Vᵀ`) and substituting into (SS-1) collapses the fourth-order tensor to a `λ×λ` matrix:

$$\widetilde H_{pq}=\sum_{i,j,k,l}U_{ip}V_{jp}\,\mathcal H_{ij,kl}\,U_{kq}V_{lq},
\qquad \Delta L=\tfrac12\,\delta\sigma^{\top}\widetilde H\,\delta\sigma \tag{SS-2}$$

[P Eq. 8–9]. This is the key practical step: a `λ×λ` problem instead of `mn×mn`.

### 3.3 Estimating H̃ — where the curvature comes from

Block-diagonal across layers, the per-layer Hessian is approximated by the **empirical Fisher** of the
model loss [P Eq. 10]:

$$\mathcal H_{ij,kl}\approx\frac1N\sum_{n=1}^{N}G^{n}_{ij}G^{n}_{kl},
\qquad G^{n}=\frac{\partial L_n}{\partial W} \tag{SS-3}$$

Contracting (SS-3) into (SS-2) gives `H̃ = (1/N) Σ_n g̃_n g̃_nᵀ` with

$$\tilde g_n=\operatorname{diag}\!\left(U^{\top}G_nV\right),
\qquad \widetilde H_{pq}=\frac1N\sum_n \tilde g_{n,p}\,\tilde g_{n,q}. \tag{SS-4}$$

[P Eq. 11–12]. **This is the decisive line.** `G_n` is a gradient of the *model loss* w.r.t. the layer
weights. It requires a forward **and backward** pass per calibration sample. There is no path from an input
covariance `XXᵀ` to `H̃`: `H̃` is a function of the loss surface, and the host decomposition `(U,V)` only
supplies the coordinate system.

### 3.4 Compensation and saliency

Partition `H̃` conformally into `(S, C)`. Pruning sets `σ_C → 0`; minimising (SS-1) over `σ_S` gives

$$\delta\sigma_S=\widetilde H_{SS}^{-1}\,\widetilde H_{SC}\,\sigma_C \tag{SS-5}$$

[P Eq. 15], and substituting back gives the loss increase and the saliency

$$\Delta L=\tfrac12\,\sigma_C^{\top}[\widetilde H^{-1}]_{CC}\,\sigma_C,
\qquad \Delta L_i=\frac{\sigma_i^{2}}{2\,[\widetilde H^{-1}]_{ii}} \tag{SS-6}$$

[P Eq. 19–20]. Two variants: **(U)** inherit the host's discarded set; **(S)** re-select `C` by lowest
saliency. Everything is closed-form: no gradients beyond the one-off `H̃`, no iterative optimisation, no
fine-tuning [P §5].

### 3.5 Hyperparameters actually used [P Appendix A]

| Quantity | Value |
| --- | --- |
| Fisher samples `N` | **16,384 – 32,768** |
| compensation scaling `α` | 1 (OPT family) / **0.1** (LLaMA-2-7B) |
| damping `d_S` | 10⁻⁵ of the mean diagonal of `H̃_SS` (all models) |
| damping `d` | model-dependent: 1 / 10⁻⁷ / 0.1 (Table 3) |
| block-truncation fraction `δ` | 0.3 |
| host whitening samples `N_cal` | 256 |
| cost of assembling `H̃` | **7.6 s per sample** (LLaMA-2-7B), 2.6 s (OPT-2.7B), H200 |

---

## 4. Differences Between the Two Methods

### 4.1 The central result: under `G = I`, SVD-Surgeon ≡ whitening-only

**Deduction.** Our contract fixes the output-space metric `G = I`, so the curvature for a linear layer is the
Hessian of the layer-wise reconstruction objective

$$L(W)=\tfrac12\operatorname{tr}\!\big((W-\widehat W)\,H_x\,(W-\widehat W)^{\top}\big),
\qquad \mathcal H_W = I_m\otimes H_x, \tag{D-1}$$

with `H_x = XXᵀ` the input activation covariance — this is exactly the `H` that `obs_group_snapshots` uses
[C `database.py:54-78`]. Substituting `I_m ⊗ H_x` into (SS-2):

$$\widetilde H_{pq}=\sum_i u_{ip}u_{iq}\cdot\sum_{j,l}v_{jp}(H_x)_{jl}v_{lq}
=\underbrace{(u_p^{\top}u_q)}_{=\,\delta_{pq}}\;(v_p^{\top}H_x v_q). \tag{D-2}$$

`U` is orthonormal [C, `torch.linalg.svd`], so the first factor is `δ_pq`: **H̃ is diagonal**. And because
whitening normalises each `v_p` in the `H_x` metric (§2.3), the diagonal is exactly 1:

$$\widetilde H = I_\lambda. \tag{D-3}$$

Two consequences follow immediately:

- **(SS-5)** gives `δσ_S = I⁻¹ · 0 · σ_C = 0`. The optimal compensation is **zero**.
- **(SS-6)** gives `ΔL_i = σ_i²/2`, i.e. the saliency is whitened magnitude — which reproduces SVD-LLM's
  Theorem 3.2 from the OBS direction.

So under the shared `G = I` objective, SVD-Surgeon's (U) variant is *identical* to SVD-LLM (W), and its (S)
variant re-derives the truncate-the-smallest rule the current code already applies. **The method cannot
strengthen the operator without importing loss curvature.**

**Measured confirmation [M].** Exact finite differences of the reconstruction loss in `σ`, on a whitened SVD
of a `64×48` matrix with a realistic ill-conditioned `H_x`:

```
rank 48  cond(Hx) 9.95e+05  ||U^T U - I|| 2.33e-15
closed-form diag: mean 1.000000  spread 4.44e-15      <- H~ = I exactly
Taylor check of H~: rel err 3.0e-14                    <- closed form is right
finite-difference off-diagonal mass: 8.9e-14            <- diagonal
Eq. (15) update under G = I: 6.7e-16                   <- zero
control, output-side curvature added: 4.1e-03           <- non-zero, machinery works
```

The control matters: the same code path produces a non-zero update once output-side coupling is present, so
the zero is a property of `G = I`, not a bug in the probe.

### 4.2 Why this is not an argument against SVD-Surgeon

SVD-Surgeon's paper never claims to help under a reconstruction metric; it explicitly targets the task loss
and reports gains that grow with compression, which is exactly the fingerprint of output-side curvature
(Table 1, LLaMA-2-7B: 8.38 → 8.34 at ratio 0.2, 16.15 → 15.71 at 0.4; OPT-6.7B at 0.7: **944.57 → 46.36**)
[P §4.2]. The method is sound; it is simply measuring a different Hessian from ours.

### 4.3 Side-by-side

| Aspect | Current SVD (SVD-LLM W) | SVD-Surgeon | OBS prune (ours) |
| --- | --- | --- | --- |
| Objective | layer-wise reconstruction `‖(W−Ŵ)X‖²` | model loss `L` (quadratic model) | layer-wise reconstruction `‖(W−Ŵ)X‖²` |
| Curvature source | input covariance `H_x = XXᵀ` | empirical Fisher of `∂L/∂W` | input covariance `H_x = XXᵀ` |
| Statistics needed | forward pass only | forward **and backward** per sample | forward pass only |
| Decision variable | rank `r` / truncation set | singular values `σ` (directions fixed) | channel/head group |
| Repair | none (provably optimal, §4.1) | `δσ_S = H̃_SS⁻¹H̃_SCσ_C` | `ΔW = −W_G(H⁻¹_GG)⁻¹H⁻¹_GM` |
| Repair magnitude under `G=I` | 0 (optimal) | **0 (D-3)** | **non-zero** |
| Closed form | yes | yes | yes |
| Training-free | yes | yes | yes |
| Calibration samples used in paper | 256 | **16,384–32,768** | 128 (ours) |

---

## 5. Covariance and Calibration Compatibility

Answers to §4.A of the brief:

1. **Same whitening formulation?** Only as a *host*. SVD-Surgeon consumes whatever `U, V` the host provides
   and applies (SS-5) on top [P §3.7]. It does not derive its own whitening.
2. **Same `H = XXᵀ`?** **No.** `H_x` enters only through `(U, V)`. Its curvature is `H̃` from `∂L/∂W`
   [P Eq. 10–12]. Conflating the two is the single most likely error in a write-up.
3. **Additional covariance/Hessian/curvature?** Yes: per-sample **loss gradients** for every compressed
   matrix, `N ≈ 16k` of them, plus the `λ×λ` Fisher `H̃` per matrix.
4. **Changed Cholesky/whitening convention?** No — the host factorization is untouched.
5. **Can it use our corrected module-specific covariances?** Yes as host statistics (and the C1 correction
   from the methodology audit remains necessary regardless, because it defines `U, V`), **no as curvature**.
   The four spaces in the brief (`attention input`, `attention output`, `MLP input`, `down input`) are
   still the right spaces for the host decomposition.
6. **Compatible with `G = I`?** Only degenerately: (D-3) shows it collapses to zero compensation. It is
   *logically* compatible (nothing breaks) and *substantively* inert.

**Calibration incompatibility [P Appendix A] [U].** The paper's `N` is 128–256× our covariance budget
(`n_cov = 128` windows × 512 tokens [C `configs/qwen05_probe.json`]). The WikiText-2 train split holds
≈2.1–2.4M tokens (tokeniser-dependent), so at 512-token windows at most ≈4,100–4,700 distinct samples
exist — fewer than the 16,384 the paper reports. Whether their `N` counts token-level or sequence-level
samples is **not stated** [U]; resolving it is a prerequisite for any attempt to reproduce their gains.
Either way, the calibration protocol would no longer be "the same calibration data" that OBS uses, which is
a `CONTRACT.md` §III.A comparison requirement.

---

## 6. Compensation Mechanism

1. **What is compensated?** The retained **singular values** `σ_S`. Not `U`, not `V`, not the weights
   directly [P §3.3, §5 Limitations].
2. **Directions?** Frozen by assumption. The paper states relaxing them is future work [P §5].
3. **Derivation.** (SS-1) with `δ = U diag(δσ) Vᵀ`, minimise over `δσ_S` after substituting
   `δσ_C = −σ_C`: the cross term `δσ_Sᵀ H̃_SC σ_C` is linear in `δσ_S`, the retained quadratic is
   `½δσ_SᵀH̃_SSδσ_S`, so the stationarity condition gives `H̃_SSδσ_S = H̃_SCσ_C` — equation (SS-5).
   Note the sign convention: the paper writes `δσ_S = +H̃_SS⁻¹H̃_SCσ_C` because `σ_C` is already the value
   being removed; `δσ_C = −σ_C` is imposed, not solved for.
4. **Relation to OBS.** Identical algebra with the parameter vector replaced by `σ`, the Hessian replaced by
   its projection `H̃`, and the deletion operator replaced by "set one coordinate to zero". Equation (SS-6)
   is OBS Eq. (6) in the new basis [P §3.6].
5. **Closed form?** Yes, `λ×λ` solve.
6. **Iterative/gradient/fine-tuning?** No optimisation loop and no fine-tuning. It *does* consume gradients,
   but only once, offline, to build `H̃` [P §3.4, §5].
7. **Training-free?** Yes, in the sense of "no parameter optimisation". **But** it violates our contract's
   *curvature* clause (`CONTRACT.md` §IV.B lists "gradient-based curvature estimation" as out of scope), even
   though it satisfies the *no-fine-tuning* clause. These are two different constraints and the documents
   currently conflate them; the brief's "training-free under the definition used by EvoHybrid-SLM" is
   therefore ambiguous and should be split into **no-training** (satisfied) and **activation-only curvature**
   (violated).
8. **Cost.** `H̃` assembly: `N` forward+backward passes. At the paper's 2.6 s/sample (OPT-2.7B, H200) and
   scaling to 0.5B, ≈0.4–0.6 s/sample on the RTX 4060 ⇒ **≈2–3 h at N = 16,384** [D/U]. Storage: `H̃` is
   `λ×λ` per matrix — for our ladder, `24×3×682² + 24×2×416²` ≈ **167 MB fp32** (84 MB fp16), on top of the
   existing 3.95 GB. Per-rung solve: `λ³/3 ≈ 1.1×10⁸` flops ⇒ milliseconds.

---

## 7. Rank Ladder and Candidate Database Compatibility

| Question (brief §4.C) | Answer |
| --- | --- |
| Can compensation be computed once and reused for all ranks? | **No.** `δσ_S` depends on the split `(S, C)` through both `H̃_SS⁻¹` and `H̃_SC`, and on `σ_C`. Each rung needs its own solve. |
| Must it be recomputed per rank? | **Yes** — but cheaply: an `λ×λ` solve per rung per matrix, ~ms. |
| Does the solution depend on the discarded set? | **Yes**, non-linearly. This is also why variant (S) changes `C` *before* compensating. |
| Nested rank ladder? | **Partially.** Directions are shared (`u_i`, `v_i` fixed); the *values* are not (`σ'_S` differ per rung). The current "one stored SVD sliced per rank" property holds for `U, V` but **not** for `A = U diag(σ)`. |
| Same dimensions / execution format? | **Yes.** `W_r = Σ_{i∈S} σ'_i u_i v_iᵀ` is still rank `r`; `SVDLinear(a, b)` is unchanged; MACs are `r(m+n)` exactly. |
| Dependencies between levels? | Only through the shared `U, V` and `H̃`; no ordering constraint, so it is still a valid discrete ladder. |

**Database implications.** Storage can stay near current levels: keep `U` and `B = Vᵀ S⁻¹` per matrix
(`U = A / σ_max` is recoverable from the stored `A`), add one 896-float `σ` vector per rung, and rebuild
`A_r = U_r diag(σ'_r)` at load time. The alternative — one `A, B` pair per rung — would inflate SVD payload
from 0.57 GB to ≈2.8 GB and break the 5 GB cap [D]. So integration is possible **without** redesigning the
database, but it does require a format change (per-rung `σ`) and a new reconstruction path.

**One undocumented risk [U].** (SS-5) is unconstrained: `σ'_S` can become **negative**. The paper does not
discuss signed singular values. A negative `σ` is harmless mathematically (`A B` remains exact) but breaks
any code that assumes `σ ≥ 0`, and inflates `‖W_r‖` if `α` is not tuned — note the paper had to use
`α = 0.1` for LLaMA-2-7B versus 1 for the OPT models [P Appendix A], which is itself evidence that the update
can over-correct.

---

## 8. OBS Fairness Assessment

The brief's worry: OBS ships selection + saliency + compensation; SVD ships truncation only. Is that
asymmetric?

**No — and §4.1 explains why.** Both operators minimise the *same* functional
`‖(W−Ŵ)X‖²_F, G = I`, subject to *different* constraint classes:

| | Constraint class | Metric-optimal member | Repair needed? |
| --- | --- | --- | --- |
| OBS prune | remove a fixed set of 64/32 channels (a coordinate subspace in the *channel* basis) | keep the group with least `tr(W_G(H⁻¹_GG)⁻¹W_Gᵀ)`, then **compensate** the survivors | yes — the metric is not diagonal in the channel basis |
| Whitened SVD | keep rank `r` in the *whitened singular* basis | truncate the smallest `σ` | **no — the metric is diagonal in that basis (D-3)** |

So "SVD has no compensation" is not a missing step; it is the statement that whitening has already
diagonalised the objective, which is precisely SVD-LLM's Theorem 3.2 and Section 3.1 ("`S⁻¹X` is
orthonormal"). Adding SVD-Surgeon under `G = I` would add a zero-valued term.

This holds together with the measured OBS ablation from the methodology audit (`docs/audit/…md` §S7): at
9.87% MLP reduction, OBS-selected + compensated 0.158 KL vs OBS-selected **without** compensation 0.327 —
compensation is *consequential* for pruning and *vacuous* for whitened truncation. That contrast is the
correct fairness argument, and it is empirical as well as theoretical.

**What would make the comparison unfair** is not the missing SVD compensation; it is (i) the broken `gate`/`up`
covariance (audit issue C1), which must be fixed before *any* operator conclusion, and (ii) giving one
operator loss curvature and not the other. Adopting SVD-Surgeon *only* for SVD would create exactly that
second asymmetry — it would strengthen SVD with information OBS is denied.

---

## 9. OBD-LLM Comparison

OBD-LLM (Li, Lee, Yin, Panda; arXiv:2604.00821) takes a K-FAC factorization of the **task-loss** Hessian and
whitens **both** input and output, `W → L_gᵀ W L_x`, then truncates in that doubly-whitened space [P abstract;
SVD-Surgeon §2 describes it as "a bidirectional (input- and output-aware) whitening under which truncated SVD
yields a loss-optimal decomposition"]. Reported gain: ~20–40% over SVD-LLM.

| Question | Answer |
| --- | --- |
| Extra information? | Output-side curvature (K-FAC `L_g`), i.e. per-sample **gradients** — same information class as SVD-Surgeon, used differently |
| Bidirectional whitening? | Yes; it changes the **decomposition**, not just the truncation set |
| Changes the objective? | Yes — from the reconstruction loss to the loss-optimal decomposition |
| Would OBS have to change too? | **Yes.** OBS would need the same output-side metric (`G = L_g L_gᵀ`) to stay symmetric, i.e. K-FAC-style OBS (LLM-Surgeon's approach) |
| Classification | **Out of scope for the primary** (contract §IV.B forbids gradient curvature); **secondary ablation only**, and only paired with loss-curvature OBS |

Relation between the two: SVD-Surgeon *corrects the values* in a fixed basis; OBD-LLM *changes the basis*.
They are complementary, not competing, and OBD-LLM is the more invasive of the two. Neither is a drop-in
replacement under `G = I`.

---

## 10. Experimental Validation Proposal

Only relevant if the adviser relaxes `G = I` (decision A is otherwise provably empty). If that happens, the
minimal experiment must answer *three* questions, not one.

**Arms (all on the corrected covariance spaces from the audit, i.e. after fixing C1):**

| Arm | Curvature | Repair |
| --- | --- | --- |
| 1. SVD-LLM (W) — current | `H_x` (activation) | none |
| 2. SVD-Surgeon (U) | loss Fisher `H̃` | `δσ_S` |
| 3. SVD-Surgeon (S) | loss Fisher `H̃` | re-select `C` + `δσ_S` |
| **4. Loss-curvature OBS (control)** | loss Fisher, per-channel Fisher of the same gradients | standard group compensation |
| 5. Dense | — | — |

Arm 4 is the one that makes the experiment interpretable: without it, arms 2–3 measure "loss curvature vs
reconstruction curvature", not "how strong is low-rank compression".

**Setting.** Qwen2.5-0.5B; calibration from the same `cov` split plus a larger Fisher split (see the `N`
caveat in §5); modules `L{00,11,23}.mlp` and `L{00,11,23}.attention` (6 of 48 blocks, enough for a sign);
rungs 1, 3 (MLP) and 2, 6 (attention) — matched to the existing ladder so MACs are identical to OBS.

**Measurements.** (1) local reconstruction error; (2) actual block-output error via the real forward;
(3) model-level KL with one block replaced; (4) WikiText-2 PPL for the all-MLP and all-attention variants;
(5) `H̃` assembly time and per-rung solve time; (6) peak VRAM.

**Decision rule for replacing the primary operator (all three must hold):**

1. Arm 2 beats arm 1 by more than the *measured* noise floor at matched realised MACs. From the audit, the
   8,192-token fitness SE is 0.0043 nats/token; a 20,5k-token test SE is 0.0029. Require a paired-bootstrap
   95% interval that excludes zero, on a test split never used for the estimate.
2. Arm 4 shows the same sign and comparable magnitude, i.e. the gain is attributable to *curvature*, not to
   the repair algebra.
3. `H̃` assembly fits the schedule: measured, not assumed. Budget ≈2–3 h per model per Fisher split.

If arm 2 beats arm 1 but arm 4 does not beat arm 1's OBS counterpart, the honest conclusion is "loss
curvature helps both operators", which is a *different* thesis (a curvature study), not an operator swap.

---

## 11. Risks and Limitations

| # | Risk | Severity | Note |
| --- | --- | --- | --- |
| R1 | Reading SVD-Surgeon as "whitening + compensation" and therefore as fairer | High | Under `G = I` the compensation is zero (D-3, measured). The fairness argument must be rebuilt on §8 instead. |
| R2 | Contract violation by adopting gradient curvature for one operator only | High | `CONTRACT.md` §IV.B; also creates a new asymmetry (loss curvature for SVD, activation for OBS). |
| R3 | Calibration mismatch: `N` = 16k vs our 128 windows; sample semantics unstated [U] | High | Blocks reproduction of the paper's gains on our data. |
| R4 | Cost: ≈2–3 h per Fisher build, on top of a 455 s database build | Medium | Feasible, but the "training-free and cheap" premise weakens. |
| R5 | Signed singular values from (SS-5); `α` had to be 0.1 for LLaMA-2-7B [P App. A] | Medium | Implementation trap; needs a clamp or a documented `α`. |
| R6 | Per-rung `σ` breaks the "one decomposition, slice per rank" storage trick | Low–Medium | Solvable with per-rung `σ` vectors + `U`,`B`; format change. |
| R7 | Attributing gains to compensation when they come from re-selection (S) | Low | The paper itself notes "most of this improvement comes from the closed-form update" [P §4.2] and (S) adds little. |
| R8 | `H̃` estimated on the dense model, then applied to a *partially* compressed block during search | Medium | Block-diagonal + local approximation; the paper only ever compresses all layers at once. Untested for our hybrid allocations [U]. |

R8 deserves emphasis: our search evaluates allocations where **some blocks are dense and some compressed**.
SVD-Surgeon's `H̃` is estimated on the dense model, so it is stale for any allocation that changes upstream
blocks. The same objection applies to OBS's `H = XXᵀ` (also dense-calibrated), so it is a *shared* limitation
— but it is a reason to prefer the cheaper statistic.

---

## 12. Recommendation and Decision Matrix

| Option | Verdict | Reason |
| --- | --- | --- |
| **A. Replace whitening-only SVD with SVD-Surgeon in the primary methodology** | **Rejected** | Under the contract's `G = I`, SVD-Surgeon's compensation is identically zero (D-3, measured at 6.7×10⁻¹⁶), so the replacement changes nothing; and its non-zero regime requires loss gradients, which `CONTRACT.md` §IV.B excludes. It would also break symmetry with OBS (loss curvature for one operator only) and require 128–256× more calibration data. |
| **B. Retain whitening-only SVD; evaluate SVD-Surgeon as a secondary ablation** | **Recommended** | The current operator is *provably* the metric-optimal member of its constraint class under the shared objective, which is a stronger fairness argument than adding a compensation step. SVD-Surgeon belongs in a documented, contract-relaxing ablation, and only paired with a loss-curvature OBS arm (arms 2–4 of §10) so the comparison stays symmetric. |
| **C. Reject SVD-Surgeon because of a specific incompatibility** | Not preferred | "Reject" overstates it: nothing in the method is wrong or unusable; it targets a different Hessian. Rejecting it outright would also throw away the best available answer to a panel question ("what would loss-aware curvature buy?"). |
| **D. Defer pending more evidence** | Not preferred | The mathematical question is settled (D-3), so there is nothing to defer on the *primary* decision. What remains unverified (`N` semantics, effect size on Qwen at our budgets) only affects the *ablation*, which B already sequences correctly. |

**Recommendation: B.**

Justification, in the four terms the brief asks for:

- **Methodological consistency** — both operators keep the same objective and the same curvature class
  (`H = XXᵀ`, `G = I`). That is precisely what makes the comparison defensible; SVD-Surgeon would break it.
- **Training-free operation** — satisfied by both; but SVD-Surgeon is *training-free yet gradient-based*, and
  the contract's constraint is the latter. Splitting the constraint into "no fine-tuning" and "activation-only
  curvature" in the documents is overdue (methodology audit M1/H2).
- **Candidate-generation feasibility** — SVD-Surgeon adds ~2–3 h of Fisher assembly and a per-rung solve, and
  forces a database format change for per-rung `σ`; the current "one decomposition, all ranks" trick survives
  only in part. Feasible, but not free.
- **Experimental fairness** — SVD-Surgeon alone would *create* an asymmetry rather than remove one. Under
  §8, the correct fairness statement is that both operators are metric-optimal in their own constraint class,
  and that the *cost* of the repair differs because whitening diagonalises the metric.

**Immediate consequences for the thesis documents** (no code change):

1. Replace the "SVD lacks compensation" framing in Ch. 2 / Ch. 3 with the §8 argument (equation D-3 +
   the measured OBS ablation 0.158 vs 0.327). This is new, defensible material.
2. Split "training-free" into **no fine-tuning** (both operators) and **activation-only curvature** (contract
   constraint), and say which one is being claimed.
3. Add SVD-Surgeon, OBD-LLM and LS-PRISM to the related-work table as *contract-relaxing* alternatives with
   their curvature requirements stated.
4. Keep the C1 covariance fix as a separate, prior task — it is a correctness bug, not an algorithm choice.

---

## 13. References

Verified against the local copies unless marked otherwise.

1. **SVD-Surgeon: Optimal Singular-Value Surgery for Large Language Model Compression.** M. Safari, F. Hutter.
   arXiv:2606.23568v1, 22 Jun 2026. §3.1–3.7, Eqs. (1)–(22), Appendix A Tables 3–4, Table 1. *(local PDF)*
2. **SVD-LLM: Truncation-aware singular value decomposition for large language model compression.**
   X. Wang, Y. Zheng, Z. Wan, M. Zhang. ICLR 2025; arXiv:2403.07378v5. §3.1–3.2, Eqs. (1)–(7),
   Theorems 3.2 / Cor. 3.3, Tables 1–3. *(local PDF)*
3. **SVD-LLM V2: Optimizing Singular Value Truncation for Large Language Model Compression.**
   X. Wang, S. Alam, Z. Wan, H. Shen, M. Zhang. *(local PDF; per-matrix compression ratios from truncation
   loss — the closest prior art to per-block rank allocation.)*
4. **Optimal Brain Decomposition for Accurate LLM Low-Rank Approximation (OBD-LLM).** Y. Li, D. Lee, R. Yin,
   P. Panda. arXiv:2604.00821v1, 1 Apr 2026. *(local PDF; bidirectional K-FAC whitening.)*
5. **Second Order Derivatives for Network Pruning: Optimal Brain Surgeon.** B. Hassibi, D. G. Stork.
   *Advances in Neural Information Processing Systems 5* (NIPS 1992); proceedings record verified on
   papers.nips.cc. *(not in the local corpus; equations quoted via the skill reference and SVD-Surgeon §3.1)*
6. **SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot.** E. Frantar, D. Alistarh.
   arXiv:2301.00774. *(1% Hessian damping, §4 ablation; local PDF.)*
7. **DarwinLM: Evolutionary Structured Pruning of Large Language Models.** S. Tang, O. Sieberling, E. Kurtic,
   Z. Shen, D. Alistarh. COLM 2026; arXiv:2502.07780v4. §3.2, Eqs. (3)–(5). *(local PDF.)*
8. **The LLM Surgeon.** T. F. A. van der Ouderaa, M. Nagel, M. van Baalen, Y. M. Asano, T. Blankevoort.
   arXiv:2312.17244v2. *(K-FAC structured pruning — the loss-curvature counterpart of OBS.)*

Internal documents cited: `docs/vault/CONTRACT.md` §IV.B (curvature scope), §III.A (comparison controls);
`docs/audit/methodology/methodology_audit_2026-12-10.md` (C1 covariance bug, OBS ablation §S7, M1/H2);
`src/evohybrid/database.py`, `src/evohybrid/contract.py`, `configs/qwen05_probe.json`.

**Probe.** `docs/research/probes/probe_svd_surgeon_gi_v2.py` — proof-by-measurement of D-3, with a control
that shows the same code path yields a non-zero update when output-side curvature is present.
