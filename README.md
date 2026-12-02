# EvoHybrid-SLM Thesis Project

## Project overview

This is an experimental evolutionary search for hybrid structured pruning and low-rank compression of Qwen-style language models. It searches module-level operator choices under a MAC budget and minimizes held-out KL divergence from the dense model.

Workflow:

1. Build a database of OBS-pruned and whitened-SVD candidates for searchable modules.
2. Run evolutionary operator selection and search under a target MAC reduction.
3. Evaluate the compressed model using held-out KL fitness and test perplexity.

Roles:

- `evohybrid.database`: Hessians, OBS/SVD ladders, serialization, resume, and reload.
- `evohybrid.qwen_model`: model/calibration loading, Hessian collection, compressed layers, KL fitness, and perplexity.
- `evohybrid.algorithm`: search grid, chromosome/mutation logic, budget handling, evolution, and result JSON.
- `evohybrid.baselines`: dense, uniform prune/SVD, default, and saved-result comparisons.

## Requirements

Python 3.10–3.12 is recommended. Core dependencies are PyTorch, Transformers, safetensors, NumPy, and packaging. CUDA acceleration is recommended for real experiments; CPU execution supports small tests. `datasets` is optional and needed only for Wikitext2 calibration.

## Environment setup

```text
git clone <repository-url>
cd thesis-evolutionary-pruning
python -m venv .venv
```

Linux/macOS:

```text
source .venv/bin/activate
```

Windows PowerShell:

```text
.\.venv\Scripts\Activate.ps1
```

```text
python -m pip install --upgrade pip
```

## Installing PyTorch

Install the appropriate PyTorch wheel before installing the project. Hardware, driver, operating system, Python version, and CUDA compatibility affect the correct wheel. Use the official selector:

https://pytorch.org/get-started/locally/

Choose the operating system, Pip, Python, and CUDA compute platform. Run the generated command first.

For an NVIDIA GPU, confirm that the driver supports the selected wheel. The wheel’s bundled CUDA runtime is separate from the NVIDIA driver and from a standalone CUDA Toolkit. A Toolkit is not normally required for this project.

For CPU-only hardware, select the CPU configuration from the official selector or install a CPU PyTorch wheel. Do not install torchvision or torchaudio.

or can use this:
`pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132`

## Installing project dependencies

For local `.txt` calibration or a local model path:

```text
pip install -e .
```

For the default Wikitext2 workflow:

```text
pip install -e ".[wikitext]"
```

Optional development tools:

```text
pip install -e ".[dev]"
```

## Verifying the environment

```text
python --version
python -c "import torch, transformers, safetensors; print('torch', torch.__version__); print('transformers', transformers.__version__); print('safetensors', safetensors.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA runtime:', torch.version.cuda); print('GPU count:', torch.cuda.device_count() if torch.cuda.is_available() else 0); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

CUDA tensor check:

```text
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA runtime:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(2, 2, device="cuda")
    print(x @ x)
PY
```

Successful CUDA detection reports `True`, a GPU count, and a device name. `False` means PyTorch cannot currently use CUDA and experiments will run on CPU. Installing the project does not guarantee CUDA support.

## Running the smoke test

The smoke test is offline and self-contained: it creates a tiny randomly initialized Qwen2 stand-in, a local tokenizer, and local calibration text. It does not download Hugging Face model weights or datasets.

```text
python -m evohybrid.smoke_test
```

It verifies OBS/SVD numerics, database round trips and resume, compressed-layer reconstruction, KL behavior, search/budget behavior, result reapplication, and module CLIs. It does not test real Qwen2.5 weights, CUDA, Wikitext2 downloads, or full-size runtime/memory.

## Typical experimental workflow

Build a database with Wikitext2:

```text
python -m evohybrid.database build --model Qwen/Qwen2.5-0.5B --out outputs/databases/qwen_db
```

Build with a local text file:

```text
python -m evohybrid.database build --model Qwen/Qwen2.5-0.5B --out outputs/databases/qwen_db --calib path/to/calibration.txt
```

Database defaults: `--dtype bfloat16`, `--store-dtype bfloat16`, `--step 0.05`, `--max-level 18`, `--calib wikitext2`, `--seq-len 512`, `--n-cov 128`, `--n-eval 32`, `--n-test 40`, `--damp 0.01`, `--hessian-batch-size 8`, `--layers all`, and `--seed 0`. `--device` selects CUDA when available. `--resume` continues; `--overwrite` replaces an existing database.

Inspect:

```text
python -m evohybrid.database info --db outputs/databases/qwen_db
```

Run hybrid search:

```text
python -m evohybrid.algorithm --db outputs/databases/qwen_db --target 0.30 --out outputs/results/result_hybrid.json
```

Search defaults: `--target 0.30`, `--generations 200`, `--lam 16`, `--seed 0`, `--strategy hybrid`, `--fitness kl`, `--p-op-switch 0.3`, `--log-every 10`, `--out search_result.json`, `--checkpoint-every 10`, `--dtype bfloat16`, `--eval-seqs 32`, `--eval-seq-len 256`, `--eval-batch-size 4`, and `--test-batch-size 4`. Strategy choices are `hybrid`, `prune`, and `svd`; fitness choices are `kl` and `proxy`. `--db-device lazy` reads payloads from disk. Use `--no-final-eval` to skip perplexity.

Run baselines:

```text
python -m evohybrid.baselines --db outputs/databases/qwen_db --target 0.30 --out outputs/results/baselines.json
```

## Experiment reproducibility

Use the same random seed when comparing strategies. Keep calibration and final test data separate. Preserve database/search configuration, software versions, hardware details, and generated JSON files.

Search JSON contains status, model/database metadata, target and strategy settings, generation/evaluation counts, best module levels and operators, selected parameter counts, realized MAC reduction, fitness history, uniform-start data, elapsed time, and optional dense/uniform/best test perplexities.

## Hardware and resource considerations

Preliminary estimates only:

- approximately 3 GB for the default database;
- approximately 2.4 GB per Hessian set in CPU RAM;
- approximately 2.5 GB for the dense KL cache;
- approximately 10 GB VRAM during search;
- up to approximately 3,201 forward passes.

Actual usage depends on model, precision, configuration, sequence counts, and hardware.

## Current verification status and limitations

A small randomly initialized Qwen2 stand-in on CPU verified OBS equivalence, whitened SVD behavior, database build/serialization/reload/resume, compressed reconstruction, KL fitness, search/budget handling, generation, and CLI operation.

Not verified: real Qwen2.5-0.5B weights, CUDA execution, actual Wikitext2 download/calibration, the full-size OBS run at all levels, and real runtime/memory measurements.

## Troubleshooting

- CUDA not detected: update the NVIDIA driver and install a PyTorch wheel that supports CUDA.
- PyTorch CPU-only: reinstall with a CUDA wheel generated by the official selector.
- Driver incompatible: use a PyTorch wheel supported by the installed driver or update the driver.
- Hugging Face download failure: check network, proxy, firewall, cache permissions, or use a local model path.
- Wikitext2 failure: install `.[wikitext]` or use `--calib path/to/calibration.txt`.
- Insufficient GPU memory: use `--db-device lazy`, CPU cache placement, smaller batches/sequences, or CPU execution.
- Insufficient CPU RAM: reduce Hessian/layer/calibration settings.
- Missing dependencies: reactivate `.venv` and run `pip install -e .` or `pip install -e ".[wikitext]"`.
