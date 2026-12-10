"""End-to-end 1.5B smoke build with peak-VRAM reporting."""
import time
import torch

from evohybrid.config import load_config
from evohybrid.database import build_database

cfg = load_config("configs/qwen15_smoke.json")
t0 = time.time()
db = build_database(cfg, "outputs/databases/qwen15_smoke_v2", overwrite=True)
print(f"\nBUILD_SECONDS {time.time() - t0:.0f}")
print(f"PEAK_VRAM_GB {torch.cuda.max_memory_allocated() / 1e9:.3f}")
print(db.info())
