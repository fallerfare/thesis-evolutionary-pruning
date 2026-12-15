"""Localise the MLP-SVD anomaly: block I/O error vs stored proxy, float32 vs bf16."""
import sys, torch, torch.nn.functional as F
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")
from evohybrid import contract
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
ids = splits["diag"][:2, :128].long().to(dev)

# capture layer-0 MLP input and output with the dense model
layer = model.model.layers[L]
cap = {}
def pre(mod, args): cap["x"] = args[0].detach().clone()
def post(mod, args, out): cap["y"] = out.detach().clone()
h1 = layer.mlp.register_forward_pre_hook(pre)
h2 = layer.mlp.register_forward_hook(post)
model(input_ids=ids)
h1.remove(); h2.remove()
x, y = cap["x"], cap["y"]

mlp = layer.mlp
def f32(mod):  # float32 view of the three matrices
    return mod.weight.float()
g, u, d = f32(mlp.gate_proj), f32(mlp.up_proj), f32(mlp.down_proj)
act = mlp.act_fn

def block_out(g, u, d, x):
    return torch.matmul(act(torch.matmul(x, g.t())) * torch.matmul(x, u.t()), d.t())

yv = block_out(g, u, d, x.float())
print("dense recompute check:", ((yv - y.float()).norm() / y.float().norm()).item())

comp = qm.Qwen2BlockCompressor(model, adapter)
for rung in (1, 2, 4):
    p = db.payload(f"L{L:02d}.mlp", "svd", rung)
    A_g, B_g = p["gate_proj.A"].float().to(dev), p["gate_proj.B"].float().to(dev)
    A_u, B_u = p["up_proj.A"].float().to(dev), p["up_proj.B"].float().to(dev)
    A_d, B_d = p["down_proj.A"].float().to(dev), p["down_proj.B"].float().to(dev)
    # offline reconstruction (float32, exactly what the proxy measures)
    Wg, Wu, Wd = A_g @ B_g, A_u @ B_u, A_d @ B_d
    yv2 = block_out(Wg, Wu, Wd, x.float())
    # executed path: bf16 factors through F.linear on the real module
    comp.set_dense()
    comp.apply([db.entry(b.name, "svd", rung) if b.name.endswith(".mlp") else db.entry(b.name, "dense", 0)
                for b in db.blocks], db)
    h1 = layer.mlp.register_forward_pre_hook(pre)
    h2 = layer.mlp.register_forward_hook(post)
    model(input_ids=ids)
    h1.remove(); h2.remove()
    yb = cap["y"].float()
    print(f"rung {rung}: rank {A_g.shape[1]}")
    print(f"   weight rel err gate {((g-Wg).norm()/g.norm()).item():.3e} up {((u-Wu).norm()/u.norm()).item():.3e} down {((d-Wd).norm()/d.norm()).item():.3e}")
    print(f"   block out rel err (float32 factors) {((yv2-yv).norm()/yv.norm()).item():.4f}")
    print(f"   block out rel err (executed bf16)   {((yb-yv).norm()/yv.norm()).item():.4f}")
    print(f"   stored block_error {db.entry(f'L{L:02d}.mlp','svd',rung).block_error}")
