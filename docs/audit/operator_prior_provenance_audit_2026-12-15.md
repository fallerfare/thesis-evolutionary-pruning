# Audit: provenance of the "SVD on attention / pruning on MLP" prior, and whether it threatens this thesis

**Date:** 2026-12-15 · **Branch:** `1.5b` · **Builds audited:** `qwen05_probe_v4` = `1c7c0d02…`,
`qwen15_probe_v4` = `a7e8ad76…` · **Probe:** `docs/audit/probes/probe_operator_prior_transfer.py`

Scope: the three sources in this repository's library that are cited for the hand assignment
(`SPQ`, `LoRAP`, `ASVD`), the evidence each actually produced, how that evidence was acquired, and
what it does to the thesis. All 57 local PDFs were text-extracted and searched for the claim; only
these three make it (see §3.4).

Reproduce the paper text this audit quotes:

```bash
OUT=C:/Users/joshua/AppData/Local/hermes/cache/scratch/corpus
mkdir -p "$OUT"
for f in docs/misc/cited/{SPQ,LoRAP,ASVD}.pdf; do
  pdftotext "$f" "$OUT/$(basename "$f" .pdf).txt"; done   # no -layout: see note
```

Note: all three are two-column PDFs, and `-layout` interleaves the two columns on each line, which
splits a sentence mid-clause and makes it unsearchable. Extraction without `-layout` follows reading
order and reproduces the quoted sentences contiguously; every quote below was machine-verified as an
exact substring of that extraction (whitespace-normalised, end-of-line hyphenation joined).

---

## 1. Executive verdict

**The premise needs one correction before it can be audited.** No source in this library establishes
that "OBS is better on MLP". What is established is that *activation/magnitude-based channel pruning*
beats low-rank approximation on the FFN sub-layer, and that *low-rank approximation* beats *published
head pruning* on the MHA sub-layer. OBS — second-order structured pruning with closed-form
compensation — has never been run against SVD per block type by anyone in this library. The thesis's
operator A is a different and more heavily equipped pruner than the one the rule was established
against: it selects units by group saliency and applies a closed-form compensation of the removal
error, neither of which LoRAP's or SPQ's pruning arms do.

**Does that hurt the thesis? No — it strengthens the motivation and exposes two sentences.**

- The rule is published *practice*, not an established law, and the strongest single piece of evidence
  for it (LoRAP Table 8) compares **two different pruning operators** across the two sub-layers
  (channel pruning on FFN, head pruning on MHA). It therefore cannot answer the thesis's actual
  question, which holds one pruning operator (OBS) fixed across both block types. That is a cleaner
  gap statement than "no paper tests it under a matched budget" and it survives with the citation
  intact.
- The rule's attention half rests on a comparison against *uncompensated* head pruning. On the current
  build the thesis's own executed local diagnostic already has OBS prune ahead of SVD on attention at
  rungs 1–2 on both models (§4). That is not a contradiction of the literature; it is the measurement
  the literature never made.
- Two things must be fixed: the §3.4 inversion sentence (over-general on its local half, and its
  model-KL half cites a superseded build), and any wording that presents the fixed-rule arm as
  reproducing the published method. Three of five stored operator-ranking artefacts are stale (§4.1).

| Dimension | Verdict |
|---|---|
| Literature support for "SVD on attention" | **Partial** — real head-to-head win, but at one 50 % operating point, one model, against uncompensated head pruning, and its spectral support is concentrated in `q`/`k`, which this thesis does **not** compress with SVD |
| Literature support for "prune on MLP" | **Strong but narrow** — a 4×+ PPL win at 50 % of the FFN sub-layer (LLaMA-7B), plus a single-model PPL-vs-memory sweep; operator is magnitude channel pruning, not OBS |
| Literature support for "OBS on MLP" | **None.** No source tests OBS per block type. The thesis owns this claim or does not make it |
| Currency of the thesis's own operator measurements | **Broken for model KL, sound for the local diagnostic.** `operator_ladder_sweep.csv`, `probe_22`, `probe_24` are all on `5f62dc21…`; current builds are `1c7c0d02…` / `a7e8ad76…` |
| Threat to the design / RQ | **Low.** The prior is weaker than the thesis's motivation assumed; the design never reads it |
| Threat to the prose | **Medium.** One live defect (Ch. 3 §3.4) and one naming problem (§3.3 baseline table) |

---

## 2. Provenance matrix

| Claim as used | Source | Exact location | What the source actually supports | Our adaptation | Strength | Remaining gap |
|---|---|---|---|---|---|---|
| SVD suits attention | **LoRAP** (Li, Tang & Zhang, arXiv:2404.09695) | §3.1, Table 1 | Percent of singular values needed to retain 80 % of weight energy: `Wq` 16.60, `Wk` 15.36, `Wv` 43.90, `Wo` 45.53 vs `Wgate` 53.42, `Wup` 54.49, `Wdown` 63.72. "the weights in MHA sub-layer exhibit a more pronounced low-rank structure" | Prior only; the SVD operator itself is SVD-LLM-style whitening | **B** | Weight-space energy at one arbitrary threshold, one model, no perplexity, no compensation, and the contrast is carried by `q`/`k` |
| SVD suits attention | **LoRAP** | §4.3, Table 8 (MHA, ratio 50 %) | Head Prune 458.93 / 414.61 PPL vs SVD\* 76.54 / 196.32 vs AWSVD 19.49 / 29.66 (WikiText-2 / PTB) | Same direction; different operator (ours is OBS) and different SVD scope (`q,o` vs `q,k,v,o`) | **A−** | One model (LLaMA-7B), one ratio, no seeds; the pruning arm is a published magnitude/activation method, **not** second-order |
| Prune suits MLP | **LoRAP** | §4.3, Table 8 (FFN, ratio 50 %) | Channel Prune 32.64 / 61.51 vs SVD 14554.00 / 19269.28, AFM 126.13 / 274.53, AWSVD 225.08 / 319.40. "in the FFN sublayer, channel pruning surpasses various low-rank approximation methods by a large margin" | OBS replaces magnitude channel pruning | **A−** | The two sub-layer cells use **different** pruning operators, so the table does not show one operator winning in one type and losing in the other |
| SVD suits attention | **ASVD** (Yuan et al., arXiv:2312.05821v5) | §3.3–3.4, Fig. 3 | Per-matrix SVD at param ratios 0.1–0.9, PPL, two layers shown: "MLP layers demonstrate higher sensitivity, indicating where more cautious truncation is necessary" | Prior only | **C** | Single-matrix, all other matrices dense, two layers visualised, **no pruning arm at all** — cannot speak to operator choice |
| SVD suits attention | **SPQ** (Yao & Gultepe, LREC 2026, pp. 6185–6195) | §6.1, Fig. 2 | "Variance-based SVD on attention layers have a lower perplexity … compared to SVD on MLP layers and all layers when compared in the same weight memory size" | Prior only | **B−** | One model (LLaMA-2-7B), PPL vs weight memory, no CIs, no seeds; a full-model SVD-only arm is not a per-block operator comparison |
| Prune suits MLP | **SPQ** | §6.2, Fig. 3 | "The resulting perplexity on the MLP layers was lower than the attention and all layers in the same weight memory" | Prior only | **B−** | Same model; the pruning unit used on **attention** is never stated (§4.2 defines row removal on MLP only) — the attention arm is not reproducible from the paper |
| The rule itself | **SPQ** §3, Fig. 1; **LoRAP** abstract, §3.1 | — | Both papers *hand-assign* the operators; neither searches them and neither tests them at a matched budget with a compensated pruning operator | This thesis searches the assignment | **A** for "the rule exists as practice" | None — this is what the thesis cites it for |

---

## 3. How each claim was acquired

### 3.1 LoRAP — the only source with a head-to-head, and it switches operators mid-comparison

Acquisition, in the paper's own order:

1. **Spectral statistic.** Table 1 reports the fraction of singular values needed for 80 % weight
   energy, per matrix. That is a *rank-efficiency* statistic in weight space — it says low-rank needs
   fewer components on `q`/`k` than on the FFN matrices. It does not compare reconstruction error at a
   matched budget, and it does not involve activations.
2. **Design inference.** "This suggests that low-rank approximation is more suitable to the MHA
   sub-layer and the FFN sub-layer deserves other compression strategies" (§3.1).
3. **A confirming experiment** (§4.3, Table 8), at 50 % of each sub-layer's parameters, LLaMA-7B:
   - MHA: Head Prune 458.93/414.61, SVD\* 76.54/196.32, AWSVD 19.49/29.66.
   - FFN: Channel Prune 32.64/61.51, SVD 14554.00/19269.28, AWSVD 225.08/319.40.

The first two steps are a *prior*; only step 3 is evidence, and step 3 has two properties that matter
here:

- **The pruning operator changes between the cells.** "Structured pruning in MHA is usually attention
  head pruning (Ma et al., 2023; Zhang et al., 2023). We compare our method with them in two
  sub-layers respectively." The MHA cell is a published magnitude/activation head-pruning baseline;
  the FFN cell is LoRAP's own activation-based channel pruning. So Table 8 compares *low-rank vs head
  pruning* on MHA and *low-rank vs channel pruning* on FFN. It establishes that low-rank is the better
  structured option **for attention given a magnitude-based head pruner**, not that pruning is
  intrinsically worse there.
- **There is no compensation anywhere.** Both pruning arms are gradient-free magnitude selection
  (Wanda-style importance in Eq. 1–2). No Hessian, no closed-form update of kept weights. A
  compensated pruner removes the dominant part of the removal error — which is precisely the
  difference between this thesis's operator A and everything LoRAP tested.

Secondary observation, directly relevant to our SVD scope and rank rule: §4.3, Table 6 shows the
within-attention parameter split `(Wq+Wk):(Wv+Wo)` changing PPL at a fixed 50 % ratio from
**88.81 → 56.38** (1:1 → 1:3). Allocation inside the attention SVD is a first-order effect. Our
contract gives every SVD matrix **one shared compression fraction per rung**, so it applies the same
rank ratio to `q` (retention 16.6) and `o` (retention 45.5) — a 2.7× spread it cannot exploit.

### 3.2 SPQ — two single-operator sweeps, and an unpublishable attention-pruning arm

SPQ's per-type evidence is Fig. 2 (SVD applied to attention / MLP / all, PPL vs weight memory) and
Fig. 3 (activation-based pruning applied to MLP / attention / all, same axes), on LLaMA-2-7B. Both
figures are whole-model runs with the operator applied to a subset of layers, read at equal *weight
memory* — not at equal MACs, not with confidence intervals, not over seeds.

Two acquisition defects:

- **The attention-pruning arm has no stated unit.** §4.2 defines the method as removing "entire
  neurons (rows of the weight matrix and corresponding biases)" from the MLP. Nothing in §4.2 or §5
  says how a row of `q_proj`/`o_proj` is grouped into a removable unit for attention, and there is no
  appendix. Un-grouped row removal does not remove whole heads and destroys head structure, so the
  "pruning on attention" curve is not reproducible from the paper and may not be a fair test of
  attention pruning at all.
- **The final recipe runs the rule far from the thesis's operating point.** Table 4's recipe is
  "MLP pruning with max ratio 0.05, attention SVD with 0.94 variance threshold" — mild pruning,
  aggressive attention compression. The thesis compresses blocks by 13.80–41.41 % (0.5B) and
  11.78–35.34 % (1.5B).

One further number from that section cuts against a blanket reading of the rule: in Fig. 7, the
**SVD-only** arm (SVD on every layer) breaks down at ~15 % compression while the **pruning-only** arm
holds to ~40 % (§6.5). Read correctly this is evidence for the rule's MLP half — SVD applied to MLP
layers is what collapses — not for "SVD is weaker" in general.

SPQ's ensemble result (Fig. 7: SPQ vs SVD-only, pruning-only and quantization-only) is evidence that
the *combination* is useful under a memory budget; it does not isolate the per-type assignment,
because the single-operator arms are whole-model with different scopes.

### 3.3 ASVD — a sensitivity observation with no pruning arm

Fig. 3 measures one matrix at a time (two layers shown), param ratio 0.1–0.9, model-level PPL with
every other matrix dense. The observation — MLP layers more sensitive — is used inside ASVD to
allocate per-layer ranks, which is legitimate for that purpose. It is a *single-unit-at-a-time*
measurement: it cannot adjudicate an all-units effect, and it never runs pruning. It supports "SVD on
MLP is expensive"; it cannot support "pruning is better on MLP".

### 3.4 Coverage check: is there a fourth source?

All 57 PDFs in `docs/misc/{sources,cited}/` were extracted and searched for the claim (regexes over
"attention"/"MHA" near "low-rank"/"SVD"/"resilient" and "MLP"/"FFN" near "sensitive"/"no low-rank",
plus the reversed prune/SVD–attention/MLP form). Results:

- Only `SPQ`, `LoRAP`, `ASVD` state the attention-vs-MLP operator claim.
- `Olica` (2506.08436) prunes FFN only and then low-rank-approximates the *calibration residual* —
  a practice precedent for pruning MLP, with no claim about attention.
- `SVD-LLM` (2403.07378) compares whole-model SVD against whole-model structured pruning (LLM-Pruner,
  SliceGPT, BlockPruner); no per-type claim.
- `LoSparse`, `LRPF`, `LLM-Surgeon`, `SVD-Surgeon`, `Optimal Brain Decomposition`, `ZipLM`,
  `EvoPress`, `DarwinLM` make no per-block-type operator claim.

So the hand rule has **three** sources in this library, and none of them tests one pruning operator
across both block types at a matched budget.

---

## 4. What the thesis's own artefacts say (and which of them are current)

### 4.1 Currency — 3 of 5 ranking artefacts are superseded

```
   current  qwen05_probe_v4    1c7c0d0286c34520
   current  qwen15_probe_v4    a7e8ad76999211f8
   artefact                                                   status
   qwen05_probe_v4/block_errors.json                          current  1c7c0d0286c3
   qwen15_probe_v4/block_errors.json                          current  a7e8ad769992
   outputs/results/operator_ladder_sweep.csv                  STALE    5f62dc2100d2
   docs/audit/probes/out/probe_22_operator_local_errors.json  STALE    5f62dc2100d2
   docs/audit/probes/out/probe_24_attention_rung4.json        STALE    5f62dc2100d2
   -> 3 of 5 artefacts are superseded by the current build
```

The only *model-KL* operator comparison in the repository (`operator_ladder_sweep.csv`) predates the
F6 ladder change. Every sentence quoting an attention/MLP operator ranking on model KL is quoting a
build the current databases supersede.

### 4.2 The current build's executed local diagnostic

`block_errors.json`, executed block-output relative L2, 16×512 = 8,192 tokens, `cov[:16]`,
**in-sample** with respect to the covariance that built each candidate. Diagnostic only — not read by
the search, not a quality estimate.

```
   qwen05_probe_v4   hash 1c7c0d0286c34520   executed_block_output_relative_l2   16x512 = 8192 tokens
   type      rung   n    prune      svd  svd/prune  blocks svd<prune
   attention    1  24   0.0628   0.0963      1.533          1/24
   attention    2  24   0.1014   0.1106      1.091         11/24
   attention    3  24   0.1348   0.1267      0.940         19/24
   attention    4  24   0.1706   0.1450      0.850         23/24
   attention    5  24   0.2043   0.1657      0.811         24/24
   attention    6  24   0.2375   0.1897      0.798         24/24
   attention    7  24   0.2730   0.2174      0.796         24/24
   attention    8  24   0.3096   0.2503      0.808         24/24
   attention    9  24   0.3506   0.2899      0.827         24/24
   attention   10  24   0.3993   0.3395      0.850         23/24
   attention   11  24   0.4572   0.4026      0.881         22/24
   attention   12  24   0.5444   0.4856      0.892         22/24
   mlp          1  24   0.1349   0.2246      1.665          0/24
   ...
   mlp          7  24   0.4737   0.5893      1.244          0/24
   -> attention: SVD first wins the mean at rung 3; rungs below it favour prune (ratio > 1)
   -> MLP: SVD wins 0 block-candidates of 168; prune wins every rung (ratio 1.24-1.66)

   qwen15_probe_v4   hash a7e8ad76999211f8
   attention    1  28   0.0852   0.1157      1.358          1/28
   attention    2  28   0.1349   0.1351      1.001         12/28
   attention    3  28   0.1790   0.1570      0.877         26/28
   ...
   attention   10  28   0.5560   0.4777      0.859         27/28
   mlp          1  28   0.1420   0.2379      1.675          0/28
   ...
   mlp          7  28   0.5023   0.6148      1.224          0/28
   -> attention: SVD first wins the mean at rung 3; rungs below it favour prune (ratio > 1)
   -> MLP: SVD wins 0 block-candidates of 196; prune wins every rung (ratio 1.22-1.68)
```

Read with the thesis's own caveat: this diagnostic does not rank like model KL (the analytic form
inverted the ranking, H1), so it does **not** establish an operator ordering at the model level. What
it establishes is that the *prior's attention half is not visible at shallow rungs in executed
block-error units* on either geometry, while its MLP half is unanimous (0 of 364 block-candidates
favour SVD).

### 4.3 The model-KL picture that the prose quotes is stale

`operator_ladder_sweep.csv` on `5f62dc21…` (2,048 test tokens, one seed, SE ≈ 2.3e-3): attention
rung 1 is a wash (0.0108 prune vs 0.0106 SVD), rung 2 favours SVD (0.0210 vs 0.0143), rung 4 favours
SVD (0.4093 vs 0.0251); MLP favours prune at every rung by 2.5–4×. The rung-4 attention prune figure
jumps 19× over rung 2 while the executed block error only grows 1.6×, and `probe_24` flagged nothing
in the block construction — so the mechanism of that jump is unexplained and the number should not be
quoted (§6, Q4).

---

## 5. Does this hurt the thesis?

**Verdict: no for the design, yes for two sentences.** Ranked by consequence.

| id | Exposure | Why it matters | Action |
|---|---|---|---|
| **E1** | The rule's attention half was established against a *different* pruning operator (published magnitude/activation head pruning; no compensation). No source tests OBS per block type. | If the thesis writes "SVD is established as better on attention", a panel that knows LoRAP can reply that the comparison was against uncompensated head pruning and that our operator A is second-order. The thesis would be claiming a law it did not inherit. | Keep the citation, narrow the claim: the rule is *published practice*; the operator-fixed comparison the thesis runs is exactly what is missing. One clause in §3.3. |
| **E2** | The strongest evidence for the rule (LoRAP Table 8) uses **two different pruning operators** in its two sub-layer cells. It cannot show that one pruning operator is better in MLP and worse in attention. | It means the literature's "differentiated compression" conclusion does not answer the thesis's question at all — which is a *cleaner* gap statement than "no paper tests it under a matched budget", and it survives the rebuttal "LoRAP already did this". | State the gap that way in §2/§3.3 and in register R12. |
| **E3** | Our SVD is a restricted form: scope `{q,o}` (k/v fixed) and one shared rank fraction, while LoRAP compresses `{q,k,v,o}` and shows 1:1 vs 1:3 allocation moves PPL 88.81 → 56.38. Within our scope `q` needs 16.6 % of singular values for 80 % energy and `o` needs 45.5 % — a 2.7× spread a shared fraction cannot use; `o` alone is only 1.26× from the MLP mean. | If SVD loses on attention anywhere, the confound is "restricted SVD", not "SVD is wrong". Conversely the thesis cannot claim to have tested the *published* attention-SVD. | Limitation line: scope and single fraction are contract choices for comparability, symmetric across arms; not an optimality claim. |
| **E4** | **Live defect.** `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md:175`: "the executed number ranks pruning ahead of SVD on attention blocks while model-level KL ranks SVD ahead". First half is rung-specific (prune ahead at rungs 1–2 only; SVD ahead from rung 3 in 19–24/24 blocks). Second half rests on a superseded build. | A methodology chapter whose only operator-enumeration sentence is wrong in one clause and stale in the other is the one place the prior is claimed as a measurement. | Rewrite rung-qualified against `1c7c0d02…`, or delete the clause. Already flagged once (`chapter3_final_verification_2026-12-14.md` P70) and still present. |
| **E5** | The prior was measured on LLaMA-7B / LLaMA-2-7B (32 heads, MHA), i.e. 4.6–14× larger than the thesis's models, non-GQA, and SPQ's cross-model table re-tests only the final recipe, never the operator assignment. | Conversely: transfer to 0.5B/1.5B Qwen2.5 GQA is untested, which is part of why the search is a study and not a repetition. | One sentence in the limitations/gap: the rule has not been re-tested at sub-2B scale or under GQA. |

Checked and **not** exposures:

- **Matching currency.** SPQ matches on weight memory, LoRAP on parameter ratio; the thesis matches on
  counted MACs. Ch. 3 line 43 establishes that, under the thesis's stated exclusions, block MAC
  reduction equals parameter reduction exactly — so the papers' axis is commensurable with ours
  *within a matrix*. (Across matrix types the compounding differs, which is why our block unit is
  `q+o` / `gate+up+down`.) This confound dissolves.
- **Prior steering the search.** Both operators exist at every rung of every block, the init parent is
  the best of three *random* feasible allocations (E10), and no rule reads the prior. The prior is
  motivation, not a control signal.
- **Wording of the baseline row.** §3.3 line 303 already says "The hand assignment of Li et al. (2024)
  and Yao & Gultepe (2026)" — practice, not law. Keep that; only the *operator set* qualifier is
  missing.
- **The freeze gate's headline** ("prune wins every MLP rung and SVD wins every attention rung") is
  already internally qualified at rung 1 ("a wash, 0.06 SE") — but it is on `5f62dc21…`, so its
  numbers need a re-run, not a rewrite.

---

## 6. Defence question bank

1. **"Isn't this a solved problem? SPQ and LoRAP already showed SVD on attention and pruning on MLP."**
   They showed it for *their* pruning operators: LoRAP's MHA cell is published magnitude/activation
   head pruning and its FFN cell is a different, activation-based channel pruner; SPQ's attention
   pruning unit is never specified. Neither runs a second-order compensated pruner on both sides. Our
   operator A is OBS with closed-form compensation, applied to the same two matrices in attention that
   head removal touches. No one has measured whether the assignment survives a compensated pruner.
2. **"Then your rule baseline is not the published method."** Correct — it is the published
   *assignment* applied to our operator set. Say exactly that in §3.3; the comparison is then honest
   and the arm is still the field's practice under our operators.
3. **"Your SVD only touches q and o. The low-rank evidence is about q and k."** The mean retained-singular-
   value contrast survives the narrower scope (1.84× MLP/SVD scope vs LoRAP's 1.89×), but it is carried
   by `q`: `o` sits 1.26× from the MLP mean and 2.74× from `q`. Both operators in our attention unit
   touch the same two matrices, so the contrast is same-scope; we simply do not inherit the `k`/`v`
   advantage.
4. **"Why is the attention prune number at rung 4 so bad?"** Unresolved and pre-flagged: 0.4093 KL at
   rung 4 vs 0.0210 at rung 2, a 19× jump for a 1.6× growth in executed block error; `probe_24` found
   no construction defect (nested head sets, 4 of 14 heads removed). Do not quote it until the sweep is
   re-run on the current build.
5. **"You claim search is needed — but the prior is right."** The prior is right on MLP in every one of
   364 current-build block-candidates and right on attention only from rung 3; the operating region at
   the 10 % budget is block reduction 13.80 %, where attention sits at rungs 1–2. Whether the prior
   holds *there* is exactly the open question, and it is not answerable from the literature.
6. **"What if the search just rediscovers the rule?"** Then the thesis reports a per-block exception
   list (which rungs and which layers deviate) and the first matched-budget test of a hand assignment
   that the field has only asserted. That outcome is already in the register as acceptable (R12,
   A03), and §5's E2 sharpens it.
7. **"Is the prior doing any work in your pipeline?"** No. It is not in the database, not in the
   fitness, not in the mutation, not in the init. It exists only as the arm the search is compared
   against and as the motivation sentence.
8. **"Why should a LLaMA-7B prior transfer to a 0.5B GQA model?"** It need not, and the thesis does not
   assume it does at the block level — that is one reason the search is per block. The prior defines
   the comparator, not the expected answer.

---

## 7. Actions

| # | Action | File | Kind |
|---|---|---|---|
| 1 | Rewrite or delete the operator-enumeration clause: rung-scope the local half, drop the model-KL half until re-measured | `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md:175` | changes a claim |
| 2 | Baseline row: "the published assignment (SPQ; LoRAP) applied to this thesis's operator set (OBS pruning; SVD on q/o only)" | same file, `:303` | wording |
| 3 | Register R12: add the *operator-switch* gap ("the MHA and FFN cells of LoRAP Table 8 use different pruning operators") beside "no paper tests it under a matched budget" | `docs/vault/decisions/decision_matrix/01_RESEARCH_FORMULATION.md` R12 | wording |
| 4 | Limitations: SVD attention scope `{q,o}`; one shared rank fraction vs LoRAP 1:3 allocation; pruning operator is OBS, not the published magnitude pruner; prior measured at 7B, non-GQA | Ch. 3 limitations table | adds scope |
| 5 | Re-run the operator ladder sweep on `1c7c0d02…` before any model-KL operator ranking is quoted in Ch. 3 or 4 | `probe_2_operator_ladder` / grid runner | measurement |
| 6 | Freeze-gate row 121: mark its numbers as `5f62dc21…`-dated and due for re-measurement; keep the direction | `docs/vault/decisions/decision_matrix/14_FREEZE_GATE.md:121` | wording |

No design-contract change is implied by any of this. Nothing here touches the operators, the ladder,
the search or the splits.

---

## 8. Reproducing the numbers

```bash
cd C:/Users/joshua/vsjycode/thesis-evolutionary-pruning
./.venv/Scripts/python.exe docs/audit/probes/probe_operator_prior_transfer.py
```

The probe reads only stored artefacts (two `manifest.json`, two `block_errors.json`, the sweep CSV,
two probe outputs) plus the LoRAP Table 1 constants it labels at source. It needs no model, no GPU and
no database payload. Its three sections are the currency check (§4.1), the per-type/per-rung table
(§4.2) and the scope-transfer arithmetic (§5, E3).

**Claim tags used in this document.** `[paper]` = verified in the named PDF at the named
section/table, with a verbatim quote; `[measured]` = a number produced by the probe above this
session; `[deduced]` = arithmetic shown; `[unverified]` = named in an action, not yet run.
