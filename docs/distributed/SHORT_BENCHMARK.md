# Short engineering benchmark, 2026-12-18

**Use adaptive scheduling for engineering trials only.** All four runs
selected child 4, retained identical survivors and produced the same 48-block
allocation at 392,887,040 MACs per token. The accepted KL differed by
0.005150990 nats between policies. A near tie could change selection.
This trial has no held-out evaluation and supports no quality claim.

## Paired Ray measurement

Probe 31 ran A/B/C/D in order with two persistent actors and reset the
estimator before each arm. Shared model, dataset and Ray setup took 73.54 s.
Each arm used Qwen2.5-0.5B, a 20% whole-model target, seed 0, one generation,
16 offspring, 4 then 1 survivors, 8192/32768/65536 tokens, batches 4/2/2 and
1024-token chunks. The coordinator ran the working optimization branch.
The desktop was on 58f0a35. The engineering run explicitly allowed differing
code revisions. The same stage, fitness, checkpoint model weights and candidate
database were used. The benchmark predates final telemetry and optional Check
import changes. Calibration came from tasks within each arm.

| Arm | Policy | Verify | Total s | Initialization s | Generation s | Verification s | Calls | Accepted KL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | Legacy | Yes | 183.91 | 8.68 | 83.99 | 44.11 | 29 | 1.200573 |
| B | Legacy | No | 162.11 | 17.01 | 101.28 | 0 | 26 | 1.200573 |
| C | Adaptive | Yes | 168.25 | 41.41 | 76.00 | 30.25 | 29 | 1.205724 |
| D | Adaptive | No | 94.79 | 17.28 | 57.73 | 0 | 26 | 1.205724 |

Totals exclude shared startup and include the initial parent evaluations,
checkpointing and reporting up to the final JSON write. Generation mean and
median coincide because each arm ran one generation. No steady-state speedup
can be inferred. The laptop's first screen varied from 8.55 to 40.30 s.
CPU regression tests overlapped part of the benchmark. These factors and fixed
run order confound the raw timing differences.

| Arm | Generation screen / mid / finalist s | Desktop tasks | Laptop tasks | Desktop busy | Laptop busy |
|---|---|---:|---:|---:|---:|
| A | 10.97 / 28.96 / 44.03 | 22 | 7 | 34.1% | 85.9% |
| B | 12.51 / 28.73 / 60.01 | 21 | 5 | 26.6% | 95.7% |
| C | 17.67 / 38.81 / 19.49 | 27 | 2 | 72.6% | 34.6% |
| D | 8.99 / 29.29 / 19.44 | 19 | 7 | 82.8% | 50.3% |

Busy fractions divide worker evaluation seconds by total evaluation barrier
time. Peak reported GPU allocation was 4.41 GiB. Desktop is an RTX 4060 Ti,
laptop an RTX 5050. Their task counts include initialization and verification.

With verification enabled, adaptive finished 15.66 s sooner (1.09x).
With verification disabled it finished 67.33 s sooner (1.71x). D took
89.12 s less than A (1.94x). Omitting verification avoids three calls whose
observed costs were 44.11 s in A and 30.25 s in C. The raw differences
between verification arms also reflect changing search and initialization
times. In C, the estimator assigned all four mid tasks to the desktop after
slow laptop screens. D used a 3/1 split. Both selected the desktop for both
search finalist tasks. Both legacy arms selected the laptop for those tasks.

Legacy A verified the finalist on the desktop and reproduced the historical
discrepancy. C verified on the same desktop and all three comparisons matched.
The independent measurements never replaced the original score. See the
[recorded allocations, stage timings and versions](paired_trial.json) and
[reproduction instructions](OPTIMIZATION.md).

## Regression checks

219 Python tests passed and 16 skipped. All seven JavaScript tests passed.
The deterministic Ray tests compare mutation traces, RNG states, survivors,
histories and allocations with the local reference over 12 generations.
Worker retirement and retries, checkpoint extension and omitted scores also
have focused coverage. No 200-generation search or experimental Grid ran.

## Standalone desktop reference

The RTX 4060 Ti ran the same one-generation staged Trial locally on 58f0a35,
with independent verification and no test data. The initial key, final
allocation and both history values matched D exactly. The existing search
timer measured 86.75 s on the desktop and 77.44 s for D (1.12x). This timer
includes the initial parent evaluations and excludes restart selection,
model loading and verification. C took 96.52 s on the same timer, slower than
the standalone desktop. The evidence does not establish a steady-state gain.
