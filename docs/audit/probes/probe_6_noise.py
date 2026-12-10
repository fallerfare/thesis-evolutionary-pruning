"""Fitness-sample noise: per-window KL spread and the SE of an 8K-token KL estimate."""
import sys, json, torch, torch.nn.functional as F, statistics as st, math
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase
from evohybrid.algorithm import entries_from_result

torch.set_grad_enabled(False)
dev = "cuda"
cfg = load_config(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/configs/qwen05_probe.json")
model = qm.load_model("Qwen/Qwen2.5-0.5B", dev, "bfloat16")
db = HybridDatabase(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2")
db.preload("cpu")
adapter = qm.Qwen2Adapter(model, cfg)
comp = qm.Qwen2BlockCompressor(model, adapter)
splits = db.load_calibration()

res = r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/outputs/results/hybrid_t010_s0.json"
entries = entries_from_result(res, db)
comp.apply(entries, db)

def per_window(ids, L):
    comp.set_dense()
    ld = F.log_softmax(model(input_ids=ids).logits.float(), -1)
    comp.apply(entries, db)
    lc = F.log_softmax(model(input_ids=ids).logits.float(), -1)
    comp.set_dense()
    kl = F.kl_div(lc, ld, reduction="none", log_target=True).sum(-1)   # [B, L]
    return kl.mean(1).tolist()          # per-window mean KL

for name, L in (("fitness", 256), ("fitness", 512), ("test", 512)):
    ids_all = splits[name]
    L = min(L, ids_all.shape[1])
    vals = []
    for i in range(0, ids_all.shape[0], 4):
        vals += per_window(ids_all[i:i+4, :L].long().to(dev), L)
    n = len(vals)
    mean = sum(vals)/n; sd = st.stdev(vals)
    print(f"{name} L={L}: windows {n}  mean KL {mean:.4f}  sd {sd:.4f}  SE(mean) {sd/math.sqrt(n):.4f}")
    for k in (4, 8, 16, 32):
        if k <= n:
            print(f"    SE of a {k}-window ({k*L} tok) estimate: {sd/math.sqrt(k):.4f}")
