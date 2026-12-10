"""OBS ablation: does group saliency (which channels) and closed-form compensation (what weights) matter?"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

torch.set_grad_enabled(False)
dev = "cuda"
cfg = load_config(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/configs/qwen05_probe.json")
model = qm.load_model("Qwen/Qwen2.5-0.5B", dev, "bfloat16")
db = HybridDatabase(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2")
db.preload("cpu")
splits = db.load_calibration()
ids = splits["test"][:8, :256].long().to(dev)
RUNG = 1
KEEP = 4864 - 480

lin = {l: {k: getattr(model.model.layers[l].mlp, k) for k in ("gate_proj", "up_proj", "down_proj")}
       for l in range(24)}
W = {l: {k: lin[l][k].weight.detach() for k in lin[l]} for l in lin}

def set_mlp(l, gate, up, down):
    mlp = model.model.layers[l].mlp
    for name, w in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
        mod = nn.Linear(w.shape[1], w.shape[0], bias=False, device=dev, dtype=torch.bfloat16)
        mod.weight.copy_(w.to(torch.bfloat16))
        setattr(mlp, name, mod)

def restore_all():
    for l in lin:
        for k, m in lin[l].items():
            setattr(model.model.layers[l].mlp, k, m)

def logits():
    return [model(input_ids=ids[i:i+4]).logits.float() for i in range(0, ids.shape[0], 4)]

restore_all()
ref = logits()

def kl(label):
    out = logits()
    tot = sum(F.kl_div(F.log_softmax(o, -1), F.log_softmax(r, -1), reduction="sum", log_target=True).item()
              for o, r in zip(out, ref))
    print(f"{label:52s} KL {tot/ids.numel():.5f}")
    restore_all()

g = torch.Generator().manual_seed(0)
variants = {}
for l in range(24):
    p = db.payload(f"L{l:02d}.mlp", "prune", RUNG)
    keep = p["idx"].long().to(dev)
    obs_c = (p["gate_weight"], p["up_weight"], p["down_weight"])
    obs_n = (W[l]["gate_proj"][keep], W[l]["up_proj"][keep], W[l]["down_proj"][:, keep])
    ridx = torch.randperm(4864, generator=g)[:KEEP].sort().values.to(dev)
    rnd_n = (W[l]["gate_proj"][ridx], W[l]["up_proj"][ridx], W[l]["down_proj"][:, ridx])
    variants[l] = (obs_c, obs_n, rnd_n)

for name, idx in (("OBS-selected + compensation (DB candidate)", 0),
                  ("OBS-selected, NO compensation", 1),
                  ("random channels, NO compensation", 2)):
    for l in range(24):
        set_mlp(l, *variants[l][idx])
    kl(f"MLP rung1: {name}")
