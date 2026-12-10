"""Counterfactual: rebuild MLP SVD rung 1 with the CORRECT input covariance and re-measure KL."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase, whitened_svd_factors
from evohybrid import contract

torch.set_grad_enabled(False)
dev = "cuda"
cfg = load_config(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/configs/qwen05_probe.json")
model = qm.load_model("Qwen/Qwen2.5-0.5B", dev, "bfloat16")
db = HybridDatabase(r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2")
db.preload("cpu")
adapter = qm.Qwen2Adapter(model, cfg)
splits = db.load_calibration()
cov_ids = splits["cov"].long().to(dev)
test_ids = splits["test"][:8, :256].long().to(dev)

# correct covariances: MLP input = input to gate_proj/up_proj; down input = intermediate
n_layers = 24
Hg = {l: None for l in range(n_layers)}
Hd_ = {l: None for l in range(n_layers)}
cnt = {}
def mk(k, store):
    def fn(_m, args):
        x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
        H = x.t() @ x
        store[k] = H if store[k] is None else store[k] + H
        cnt[(k, id(store))] = cnt.get((k, id(store)), 0) + x.shape[0]
    return fn
hs = []
for l in range(n_layers):
    lay = model.model.layers[l]
    hs.append(lay.mlp.gate_proj.register_forward_pre_hook(mk(l, Hg)))
    hs.append(lay.mlp.down_proj.register_forward_pre_hook(mk(l, Hd_)))
body = getattr(model, "model", model)
for i in range(0, cov_ids.shape[0], 8):
    body(input_ids=cov_ids[i:i+8], use_cache=False)
for h in hs: h.remove()
for l in range(n_layers):
    Hg[l] = (Hg[l] / cnt[(l, id(Hg))]).cpu()
    Hd_[l] = (Hd_[l] / cnt[(l, id(Hd_))]).cpu()

def damp(H, d=0.01):
    H = ((H + H.t()) * 0.5).double()
    H.diagonal().add_(d * max(float(H.diagonal().mean()), 1e-12))
    return H

def factors(W, H, r):
    A, B = whitened_svd_factors(W, damp(H))
    return A[:, :r].float(), B[:r].float()

rank = cfg.svd_ranks("mlp")[1]
print("mlp rung1 rank", rank)

comp = qm.Qwen2BlockCompressor(model, adapter)
dense_entries = [db.entry(b.name, "dense", 0) for b in db.blocks]

def kl_of(apply_fn, label):
    comp.set_dense()
    apply_fn()
    ref = None
    kl = 0.0
    for i in range(0, test_ids.shape[0], 4):
        b = test_ids[i:i+4]
        comp.set_dense(); ld = F.log_softmax(model(input_ids=b).logits.float(), -1)
        apply_fn(); lc = F.log_softmax(model(input_ids=b).logits.float(), -1)
        kl += F.kl_div(lc, ld, reduction="sum", log_target=True).item()
    print(f"{label:40s} KL {kl/test_ids.numel():.5f}")

def apply_broken():
    comp.apply([db.entry(b.name, "svd", 1) if b.block_type == "mlp" else db.entry(b.name, "dense", 0)
                for b in db.blocks], db)

def apply_fixed():
    for l in range(n_layers):
        lay = model.model.layers[l]
        mlp = lay.mlp
        g, u, d = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        Ag, Bg = factors(g, Hg[l], rank)
        Au, Bu = factors(u, Hg[l], rank)
        Ad, Bd = factors(d, Hd_[l], rank)
        dt = torch.bfloat16
        mlp.gate_proj = qm.SVDLinear(Ag.to(dt), Bg.to(dt), None)
        mlp.up_proj = qm.SVDLinear(Au.to(dt), Bu.to(dt), None)
        mlp.down_proj = qm.SVDLinear(Ad.to(dt), Bd.to(dt), None)

kl_of(apply_broken, "MLP svd rung1 (stored, wrong H)")
kl_of(apply_fixed, "MLP svd rung1 (correct MLP-input H)")
comp.set_dense()
