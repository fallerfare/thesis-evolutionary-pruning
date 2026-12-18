# Distributed fitness replay, 2026-12-18

## Evidence

Trial 1797575332-0334f4cd used Qwen2.5-0.5B at 20%, seed 0, one generation.
The checkpoint parent key retrieves the three search scores below directly.
Stage survivors were [4,5,1,8], [4], [4]. Child 4 beat 1.486604254 and was accepted.
The initial comparison is the winning restart against the generation-zero
parent screen. The final three comparisons are the accepted allocation against
reporting passes. The task IDs include batch, stage and input position.

| Allocation and stage | Desktop task | 4060 Ti | Laptop task | 5050 | Absolute gap |
|---|---|---:|---|---:|---:|
| Initial screen | b3.s0.t0 | 1.499583483 | b1.s0.t1 | 1.497870937 | 0.001712546 |
| Parent screen | b4.s0.t4 | 1.252110846 | b7.s0.t0 | 1.255207680 | 0.003096834 |
| Parent mid | b8.s1.t0 | 1.192522854 | b5.s1.t0 | 1.195305014 | 0.002782160 |
| Parent finalist | b6.s2.t0 | 1.205724287 | b9.s2.t0 | 1.200573297 | 0.005150990 |

Independent trial manual-u78HPA7y has identical initial key, final per-block
allocation, seed, search/build hashes, split checksums and chunk size. It
reverses the finalist workers. Search returned 1.200573297 on the laptop and
reporting returned 1.205724287 on the desktop. Both values follow the worker
to full logged precision. This explains the discrepancy at the dispatch level.
The experiment does not isolate a specific CUDA kernel, driver or GPU feature.

Both original workers reported Python 3.11.9, torch 2.15.0+cu132, Transformers
5.27.1, NumPy 2.4.6 and safetensors 0.8.0. The Ray worker and local path use
the same stage builder. Screen uses 32 x 256 tokens, batch 4, cached teacher.
Mid and finalist use 64 and 128 x 512 tokens respectively, batch 2, streamed
teacher in 1024-token chunks. Both paths compute float32 log-softmax and
store teacher log probabilities in fp16 on CPU. KL sums all positions without
a label mask and divides by token count. Streaming restores dense state then
reapplies entries each chunk. The coordinator collects by input index.

## Baseline and implications

The original log has 29 successful tasks. Desktop completed 17 in 57.71 worker
seconds and laptop 12 in 119.06. Mean screen/mid/finalist seconds were
0.783/9.440/19.213 and 1.515/17.303/36.170. The three serial reporting calls
accounted for 46.13 seconds of logged wall time. This is potential avoided
work only. The recorded search timer was 99.68 s. No optimized speedup was measured.

Three restart screens select the initial allocation. The initial finalist
establishes the acceptance threshold. The repeated initial screen supplies
the paired screen diagnostic. The staged caches support selection and the
parent history retains the accepted score. The three final calls are reporting
only. A cached score can describe what search observed, but substituting a
score from another worker is unsafe for an independent measurement.
Checkpoint resumes may also change batch settings. A comparison needs the
same allocation, database, model, stage tokens, precision, batching, chunking
and execution environment. Held-out metrics remain separate.

Neither observed one-generation decision changed. Near ties in prior mixed
worker runs warrant review. No evidence here invalidates a particular previous
result. Changing assignment can affect ranking, acceptance and later mutations.
Before changing dispatch, choose whether to standardize on one validated
execution environment or approve a separate numerical comparability study.
No build, search, evaluation or checkpoint identity was changed.

## Reproduction

Run from the repository root with the project environment and cached data.
Use a fresh output path per machine. The sibling trial.checkpoint.json is required.

    PYTHONPATH=src python docs/audit/probes/probe_30_trial_replay.py PATH/trial.json DB_PATH replay.jsonl

The diagnostic repeats each allocation twice and observes window reductions
alongside production KL. Its times include extra reductions and cannot measure
throughput. Compare the JSONL records by chromosome and stage. The original
trial files are unchanged.

Local RTX 5050 replay on distribute-optimized reproduced all four laptop
Ray scores exactly. Every paired window delta was zero across 256 windows
(32 + 32 + 64 + 128). Peak allocated CUDA memory was 4,733,463,552 bytes.
Desktop per-window differences were not measured. Local evidence is in
outputs/runtime/diagnosis/local.jsonl, outside version control.
