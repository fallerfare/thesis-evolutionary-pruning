# D1 gate investigation — why `test_uneven_pruned_equivalence` was intermittent

**Date:** 2026-12-12 · **Branch:** `1.5b` · **Scope:** test-only. The attention implementation
(`adapters/qwen.py`, `SearchedAttention`) was **not** touched, and no tolerance was changed before the
cause was measured. Evidence scripts: `docs/audit/probes/probe_d1_tolerance.py`,
`probe_d1_mechanism.py`, `probe_d1_cache_tolerance.py`.

## 1. Symptom

`tests/test_attention_d1.py::test_uneven_pruned_equivalence` failed for 3 of its 5 parametrisations in
one full slow run (`removed=[3]`, `[3,10]`, `[2,3,4,5]`), then passed 80/80 in the two runs after that
and 6/6 in isolation. The failure is **not** a near-threshold drift: when it fires it is a jump.

| removal set | failing draws / 40 | worst max&#124;Δlogits&#124; | median max&#124;Δlogits&#124; |
| --- | --- | --- | --- |
| `[3]` | 3 | 0.328 | 0.0 |
| `[3, 10]` | 1 | 0.219 | 0.0 |
| `[0, 1, 7, 8]` | 1 | 0.313 | 0.0 |
| `[2, 3, 4, 5]` | 1 | 0.281 | 0.0 |
| `[0, 1, 2, 3, 4, 5, 7, 8]` | 1 | 0.328 | 0.0 |

Logit scale is 18–25, so a fired failure is 1–6% of the scale. The median draw is bitwise equal.

## 2. The two paths under test

* **Reference:** stock dense attention with the removed heads' 64 `o_proj` columns zeroed.
* **Candidate:** `SearchedAttention.set_prune` — `q` built for the retained heads only, `k`/`v` dense,
  gathered to the *original* query→KV identity via `index_select`, then `o_proj` with the retained
  columns.

Both are layer-0-local: only `L00.attention` is swapped, the rest of the model stays dense.

## 3. Localisation

| Experiment | Result | Reading |
| --- | --- | --- |
| Both paths in **float64** (same code, same masks) | final logits **bitwise equal**; block output ≤ 8.8e-16 | the head-removal / column-zeroing identity is **exact** |
| bf16 block output, benign draw | 0 / 28 672 elements differ | the paths agree bitwise when rounding does not split them |
| bf16 block output, failing draw | 4–75 / 28 672 elements differ, max 3.1e-5…6.1e-5 (= 1…26 bf16 ulp) on a 0.395-scale output | a handful of elements off by ulps, not a shifted pattern |
| bf16 block output over 20 draws | median 0 elements; max 129 elements (0.45%); max 6.1e-5 | the discrepancy is input-dependent, not structural |
| `q` projection, 896-row vs retained-row GEMM | **0 / 26 624** elements differ | the q path is bitwise identical |
| `o_proj` isolated: 896 zero-padded columns vs 704 retained columns, identical input | **0 / 28 672** differ in bf16 (7.5e-8 relative in fp32) | the o projection is not the cause |
| Final logits, bf16 | 0 on benign draws, 0.24–1.09 on failing draws | 23 further layers amplify a 1-ulp block flip by ~10⁴ |

**Verdict: numerical, not structural.** The difference enters in the attention core — the batched
SDPA/eager kernel sees 11 heads instead of 14 (+`repeat_kv`), so its reduction order differs and a few
block-output elements land on the other side of a bf16 rounding boundary. Everything before and after
that kernel is bitwise identical, and the whole discrepancy disappears in float64.

## 4. Why the gate was intermittent

Two independent faults compounded:

1. **`atol=1e-5, rtol=0` on the final logits is below the noise floor of the measurement.** The
   observable is a 23-layer bf16 cascade; a single 1-ulp change in the layer-0 block output becomes
   0.24–1.09 in the logits. No tolerance near 1e-5 can hold there for arbitrary inputs.
2. **The test drew its input ids unseeded** (`torch.randint(0, 1000, (2, 16))`), so every run was a
   different input and the pass/fail was a lottery — about 2.5–7.5% per parametrisation.

## 5. What a real structural defect looks like

Negative controls at the same observable (layer-0 block output, bf16, 28 672 elements, scale 0.395):

| defect | elements differing | max&#124;Δblock&#124; | relative | max&#124;Δlogits&#124; |
| --- | --- | --- | --- | --- |
| every retained head routed to KV head 0 | 28 629 / 28 672 (99.9%) | 8.2e-2…9.2e-2 | 21–23% | 14.7–18.9 |
| **one** retained head mis-routed | 28 539–28 572 (99.6%) | 4.9e-2…5.3e-2 | 12–13% | 15.5–18.9 |
| correct mapping, worst rounding seen | ≤ 129 | 6.1e-5 | 0.015% | ≤ 1.09 |

Separation between the rounding floor and the *smallest* plausible structural defect is ≈ 800×.

## 6. Tolerance chosen

| assertion | bound | evidence |
| --- | --- | --- |
| layer-0 block output | **1e-3** | 16× above the worst rounding seen (6.1e-5); 49× below the smallest structural signal (4.9e-2); measured 0.0 on the seeded input |
| final logits | **4.0** | 3.7× above the worst cascade seen (1.09); 3.7× below the smallest structural signal (14.7) |
| KV-cache path | logits **1e-4** kept, block output **1e-3** added | the 8-token prefill path measured **exactly 0.0** at every step over 10 draws, so its existing bound is a real bound, not a noise-limited one |

An fp32 end-to-end gate would also be defensible (measured 1.1e-4…3.2e-4 over 12 draws), but it costs a
second model in the fixture; the block-output assertion is the sharper and cheaper observable.

## 7. Change applied

`tests/test_attention_d1.py`:

* input ids are now drawn from `torch.Generator(device=DEVICE).manual_seed(0)` — the gate is
  deterministic and independent of test ordering;
* new `_block_output()` helper captures the layer-0 attention block output and the logits in one
  forward through the real HF path;
* `test_uneven_pruned_equivalence` asserts the block output (≤ 1e-3) as the primary claim and keeps a
  coarse end-to-end logits check (≤ 4.0);
* `test_kv_cache_equivalence` additionally asserts the block output per step (≤ 1e-3) and keeps its
  1e-4 logits bound;
* the module docstring records the measurements above, so the numbers travel with the test.

Not changed: `adapters/qwen.py` (no implementation edit), `contract.py`, and the pruning/ladder code.

**Verification.** `tests/test_attention_d1.py` 8/8 six consecutive times; full slow suite 80/80;
fast suite 64 passed / 16 skipped. A scratch negative control (not committed) drives the same assertion
arithmetic with a wrong `query_to_kv`: correct → 0.0 (pass), single head mis-routed → 3.5e-2 (fail),
all heads → 7.6e-2 (fail), so the rewritten gate still rejects a structural fault.

## 8. Residual risk

* A bf16 end-to-end comparison at 16 tokens is noise-limited by construction; the block-output
  assertion is the one that carries the claim. Do not re-tighten the logits bound without a new
  measurement.
* If a future kernel/driver change pushes the block-output difference above 1e-3, the gate fails
  loudly — that is intended, and it is ~16× above today's observed floor, not 10⁴×.
* The 4.0 logits bound would not catch a defect that perturbs only deep layers; nothing in this gate
  claims to. The dense round-trip test and the block-output assertion are the ones that do.

## Reproduce

```
.venv/Scripts/python.exe docs/audit/probes/probe_d1_tolerance.py     # fp64 control, failure rate
.venv/Scripts/python.exe docs/audit/probes/probe_d1_mechanism.py     # localisation + negative controls
.venv/Scripts/python.exe docs/audit/probes/probe_d1_cache_tolerance.py
EVOHYBRID_SLOW=1 .venv/Scripts/python.exe -m pytest tests/test_attention_d1.py -q
```

`probe_d1_failing_ids.json` pins the failing draw used by `probe_d1_mechanism.py`, so the localisation table
reproduces exactly instead of re-searching.
