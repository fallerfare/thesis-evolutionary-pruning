# OBS and SVD pairing at 30% whole-model reduction

15 December 2026 · Qwen2.5-0.5B · Counted linear MACs per processed token

**30% is the highest planned budget in this study.** The paired ladder can reach it with all 24 MLPs at rung 4 (SVD rank 458). Rung 3 alone is insufficient even with maximal attention compression. The data do not establish a quality threshold at 30%.

This is a model-free arithmetic check of [the current configuration](../../configs/qwen05_probe.json). Its build hash matches the [v4 re-audit](probes/out/probe_ch3_reaudit.json), which records all seven SVD rungs in every MLP. [Probe 23](probes/out/probe_23_svd_resolution.json) includes a historical eighth MLP rung at rank 189. That rung is absent from v4. Rung 0 always uses dense weights.

## What each step matches

For attention, removing one query head saves 114,688 MACs from q and o. The fixed k and v projections cost 229,376 MACs together. The paired cost for SVD is 229,376 + 3,584r. At rung k, choosing r = 448 − 32k matches OBS exactly. Rungs 1–12 use ranks 416, 384, 352, 320, 288, 256, 224, 192, 160, 128 and 64.

For the MLP, 32 channels form one OBS group. A ladder step removes 15 such groups, or 480 channels. OBS costs 3 × 896 × (4,864 − 480k). The shared SVD rank across gate, up and down costs 3 × (896 + 4,864) × r = 17,280r. Each OBS step saves 1,290,240 MACs, equivalent to 74⅔ SVD ranks. The implementation solves each rung independently. Subtracting 75 ranks repeatedly would accumulate error.

| Rung | Channels removed | SVD rank | OBS MACs | SVD MACs | SVD − OBS | Gap as % of dense MLP |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 480 | 682 | 11,784,192 | 11,784,960 | +768 | +0.00587% |
| 2 | 960 | 607 | 10,493,952 | 10,488,960 | −4,992 | −0.03818% |
| 3 | 1,440 | 533 | 9,203,712 | 9,210,240 | +6,528 | +0.04993% |
| 4 | 1,920 | 458 | 7,913,472 | 7,914,240 | +768 | +0.00587% |
| 5 | 2,400 | 383 | 6,623,232 | 6,618,240 | −4,992 | −0.03818% |
| 6 | 2,880 | 309 | 5,332,992 | 5,339,520 | +6,528 | +0.04993% |
| 7 | 3,360 | 234 | 4,042,752 | 4,043,520 | +768 | +0.00587% |

Every pair passes the [0.1% switch tolerance](../../src/evohybrid/database.py) relative to the dense block. The denominator for MLP is 13,074,432. Per-rung closeness does not guarantee that a switch respects the global ceiling. The [operator mutation](../../src/evohybrid/algorithm.py) checks the resulting allocation. Even with identical rung indices the two pure arms can differ by up to 24 × 6,528 = 156,672 MACs (0.03172 whole-model percentage points). Check each arm against its anchor.

**Rounding discrepancy.** [The implementation](../../src/evohybrid/contract.py) rounds the ideal rank to the nearest integer. Applying the design contract’s literal positive-rank `int(...)` rule to the same retained fraction would floor it. At MLP rungs 1, 4 and 7 that produces ranks 681, 457 and 233 and a gap of −16,512 MACs per block (−0.12629%), outside the gate. At rungs 3 and 6 it also changes the rank by one, but those pairs still pass. These conclusions use the audited nearest-rank implementation. Reconcile the wording through the existing approval process before describing the two rules as equivalent. No rule or source code was changed.

## Where the 30% constraint binds

The fixed language-model head costs 136,134,656 MACs. The 493,961,216 dense total gives a hard ceiling of 345,772,851, leaving 209,638,195 for the 48 blocks. They must save at least 41.4135% in aggregate. Neither operator needs a 30% reduction at every block. For example, MLP rung 3 saves 29.6053% under OBS and 29.5553% under SVD on that block alone.

| Allocation across all 24 layers | OBS-only reduction | SVD-only reduction |
|---|---:|---:|
| Attention 12, MLP 3 | 25.49338% | 25.46167% |
| Attention 12, MLP 4 | 31.76225% | 31.75852% |
| Attention 12, MLP 7 | 50.56884% | 50.56511% |

These rows measure capacity at different depth caps. The last row is an arithmetic maximum over this ladder. It cannot establish acceptable model quality. The maximum with all MLPs capped at rung 3 proves that at least one MLP must reach rung 4 or deeper.

**Concrete paired allocation.** Give 3 attention blocks rung 8 and 21 attention blocks rung 9 (SVD ranks 192 and 160). Give all 24 MLPs rung 4. Use exactly the same block assignments for both pure arms. The attention contribution is 3 × 917,504 + 21 × 802,816 = 19,611,648 MACs. Add the fixed head and 24 MLPs.

| Arm | Total MACs | Whole-model reduction | MACs below ceiling |
|---|---:|---:|---:|
| OBS only | 345,669,632 | 30.02090% | 103,219 |
| SVD only | 345,688,064 | 30.01716% | 84,787 |

Both lie inside the 0.5 percentage-point search band and the stricter [0.05 percentage-point reporting margin](../../src/evohybrid/matching.py) of 246,981 MACs below the anchor. The gap between arms is 18,432 MACs. With every attention block at rung 9 and every MLP at rung 4, the two arms would instead reach 30.09055% and 30.08682%. Both would pass the search band and miss the reporting margin. Mixing adjacent rungs across layers closes that gap.

A second example uses 12 attention blocks each at rungs 6 and 7, plus 19 MLPs at rung 4 and five at rung 5. OBS reaches 30.00348% and SVD reaches 30.00558%. The two examples establish reachability and do not predict the allocation selected by search.

## Evidence for the thesis

The [decision audit, R15](decision_items_audit_2026-12-13.md) withdrew the proposed SVD limit. [ASVD](https://arxiv.org/abs/2312.05821) reports a demonstrated compression range. It does not derive a ceiling for this project's counted MACs. The [December 15 probe map](probe_experiments_methodology_map_2026-12-15.md) also rejects the earlier rank-collapse explanation. A minimum MLP rank of 234 out of 896 is above the configured rank floor of 8. The 30% minimum kept-width rule applies to the OBS MLP ladder and is distinct from the whole-model budget and SVD rank fraction.

The [re-audit](chapter3_defensibility_reaudit_2026-12-14.md) observes higher local SVD error on every MLP rung in the in-sample diagnostic. Any claim about end-to-end degradation requires held-out test KL and perplexity across matched runs and seeds. Establishing a critical threshold would additionally require a defined failure criterion and evidence around that boundary.

## Reproduce from the repository root

Run this Python snippet from the repository root. It uses the configuration and cost functions without loading weights.

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from evohybrid import contract as c
from evohybrid.config import load_config

cfg = load_config("configs/qwen05_probe.json")
audit = json.loads(Path("docs/audit/probes/out/probe_ch3_reaudit.json").read_text(encoding="utf8"))
assert cfg.build_hash == audit["build_hash"]
d = cfg.dims
whole = d.whole_model
lo, hi = c.budget_band(0.30, cfg.search["budget_band_delta"], d)
margin = round(0.0005 * whole)
tables = {}
for kind, steps in (("attention", cfg.attention_rungs), ("mlp", cfg.mlp_rungs)):
    obs = [c.block_macs(kind, "prune", k, d) for k in steps]
    svd = [obs[0]]
    for i, rank in enumerate(cfg.svd_ranks(kind)[1:], 1):
        svd.append(c.block_macs(kind, "svd", rank, d))
        gap = svd[i] - obs[i]
        print(kind, i, rank, obs[i], svd[i], gap, 100 * gap / obs[0])
        assert abs(gap) <= 0.001 * obs[0]
        if kind == "attention":
            assert gap == 0
        else:
            floor_gap = c.mlp_svd_macs(obs[i] // 17280, d) - obs[i]
            assert (abs(floor_gap) > 0.001 * obs[0]) == (i in (1, 4, 7))
    tables[kind] = (obs, svd)

for arm, a, m in zip(("OBS", "SVD"), tables["attention"], tables["mlp"]):
    for depth in (3, 4, 7):
        cost = d.lm_head + d.layers * (a[12] + m[depth])
        print(arm, "depth cap", depth, 100 * (1 - cost / whole))
        assert (cost <= hi) == (depth >= 4)
    for attn, mlp in (([8]*3 + [9]*21, [4]*24), ([6]*12 + [7]*12, [4]*19 + [5]*5)):
        cost = d.lm_head + sum(a[i] for i in attn) + sum(m[i] for i in mlp)
        assert lo <= cost <= hi and hi - cost <= margin
        print(arm, cost, 100 * (1 - cost / whole), hi - cost)
    uniform = d.lm_head + d.layers * (a[9] + m[4])
    assert lo <= uniform <= hi and hi - uniform > margin
    print(arm, "uniform", 100 * (1 - uniform / whole))
```
