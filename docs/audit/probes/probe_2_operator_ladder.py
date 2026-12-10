"""Diagnostic: is the SVD arm numerically broken, or just weak?"""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")

from evohybrid import contract
from evohybrid.adapters import qwen as qm
from evohybrid.database import HybridDatabase, HybridDatabase as DB

torch.set_grad_enabled(False)
dev = "cuda"
model = qm.load_model("Qwen/Qwen2.5-0.5B", dev, "bfloat16")
db = HybridDatabase(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2")
db.preload("cpu")
splits = db.load_calibration()
adapter = qm.Qwen2Adapter(model, __import__("evohybrid.config", fromlist=["x"]).load_config(
    r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/configs/qwen05_probe.json"))
comp = qm.Qwen2BlockCompressor(model, adapter)

ids = splits["test"][:8, :256].long().to(dev)

def kl(ref, logits):
    return F.kl_div(F.log_softmax(logits.float(), -1), ref, reduction="sum", log_target=True).item() / ids.numel()

comp.set_dense()
ref = F.log_softmax(model(input_ids=ids).logits.float(), -1)

def run(entries, label):
    comp.apply(entries, db)
    out = model(input_ids=ids).logits
    print(f"{label:44s} KL {kl(ref, out):.5f}")
    comp.set_dense()
    return out

blocks = db.blocks
dense_entries = [db.entry(b.name, "dense", 0) for b in blocks]

def sel(bt, op, rung):
    return [db.entry(b.name, op, rung) if b.block_type == bt else db.entry(b.name, "dense", 0)
            for b in blocks]

for bt in ("attention", "mlp"):
    for op in ("svd", "prune"):
        for rung in (1, 2, 4):
            run(sel(bt, op, rung), f"{bt:9s} {op:6s} rung {rung} (all 24 layers)")

# all-SVD at rung 2
allv = [db.entry(b.name, "svd", 2) for b in blocks]
run(allv, "ALL svd rung 2")
allp = [db.entry(b.name, "prune", 2) for b in blocks]
run(allp, "ALL prune rung 2")

# --- is the stored factorisation faithful to the dense weight? ---
b0 = blocks[0]
p = db.payload(b0.name, "svd", 2)
W = model.model.layers[b0.layer].self_attn.o_proj.weight.float()
A, B = p["o_proj.A"].float().to(dev), p["o_proj.B"].float().to(dev)
Whit = A @ B
print("\no_proj svd rung2: ||W-AB||/||W|| =", ((W - Whit).norm() / W.norm()).item())
H = torch.load if False else None
# H-weighted error using the stored calibration covariance
cov = adapter.collect_covariances(splits["diag"], device=dev)
Ho = cov[f"L{b0.layer:02d}.o_input"].to(dev).float()
D = (W - Whit)
print("o_proj H-weighted rel err =", ((D @ Ho) * D).sum().item() / ((W @ Ho) * W).sum().item())
print("stored proxy              =", db.entry(b0.name, "svd", 2).proxy_error)
print("bf16 A dtype", db.payload(b0.name, "svd", 2)["o_proj.A"].dtype)
print("cond(H_o) =", torch.linalg.cond(Ho).item())
