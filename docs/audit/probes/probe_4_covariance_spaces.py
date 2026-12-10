"""Confirm: gate/up whitening uses the attention-input covariance, not the MLP input."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

torch.set_grad_enabled(False)
dev, L = "cuda", 0
cfg = load_config(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/configs/qwen05_probe.json")
model = qm.load_model("Qwen/Qwen2.5-0.5B", dev, "bfloat16")
db = HybridDatabase(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2")
db.preload("cpu")
adapter = qm.Qwen2Adapter(model, cfg)
splits = db.load_calibration()
ids = splits["diag"].long().to(dev)          # the SAME split the proxy uses

layer = model.model.layers[L]
cap = {}
for name, mod in (("q_in", layer.self_attn.q_proj), ("gate_in", layer.mlp.gate_proj),
                  ("down_in", layer.mlp.down_proj), ("o_in", layer.self_attn.o_proj)):
    mod.register_forward_pre_hook(lambda m, a, k=name: cap.__setitem__(k, a[0].detach()))

f = getattr(model, "model", model)
buf = {}
def hook(_m, args):
    x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
    for k in list(cap):
        pass
    return None
# accumulate three covariances in one pass
acc = {k: 0.0 for k in ("q_in", "gate_in", "down_in", "o_in")}
n = {}
def make(k):
    def fn(_m, args):
        x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
        H = x.t() @ x
        acc[k] = acc[k] + H if torch.is_tensor(acc[k]) else H
        n[k] = n.get(k, 0) + x.shape[0]
    return fn
hs = [layer.self_attn.q_proj.register_forward_pre_hook(make("q_in")),
      layer.mlp.gate_proj.register_forward_pre_hook(make("gate_in")),
      layer.mlp.down_proj.register_forward_pre_hook(make("down_in")),
      layer.self_attn.o_proj.register_forward_pre_hook(make("o_in"))]
for i in range(0, ids.shape[0], 8):
    f(input_ids=ids[i:i+8], use_cache=False)
for h in hs: h.remove()
H = {k: (v / n[k]).cpu() for k, v in acc.items()}
print("counts", n)
for k in H: print(f"  H[{k}] trace {H[k].trace():.4f}  diag mean {H[k].diagonal().mean():.4f}")

stored = db.load_calibration  # not needed
mlp = layer.mlp
g = mlp.gate_proj.weight.float()
p = db.payload(f"L{L:02d}.mlp", "svd", 1)
Wg = (p["gate_proj.A"].float().to(dev) @ p["gate_proj.B"].float().to(dev))
D = (g - Wg)

def hwerr(D, W, Hm):
    Hm = Hm.to(dev).float()
    return (((D @ Hm) * D).sum() / ((W @ Hm) * W).sum()).item()

print("\ngate rung1 rank", p["gate_proj.A"].shape[1])
print("  H-weighted err vs attention-input H :", hwerr(D, g, H["q_in"]))
print("  H-weighted err vs true MLP-input H  :", hwerr(D, g, H["gate_in"]))
print("  plain weight rel err                :", ((D.norm()/g.norm()).item()))
d = mlp.down_proj.weight.float()
Wd = (p["down_proj.A"].float().to(dev) @ p["down_proj.B"].float().to(dev))
print("  down: vs true down-input H", hwerr(d - Wd, d, H["down_in"]))
