#!/usr/bin/env python3
"""
Offline end-to-end check of the whole pipeline on a TINY RANDOMLY-INITIALISED
Qwen2 model (same module structure as Qwen2.5-0.5B: GQA, biased q_proj, ...).
Runs on CPU in about a minute, needs no network and no real weights.

    python smoke_test.py

What it verifies
  1. the torch OBS / whitened-SVD operators equal the original NumPy reference
  2. OBS beats naive column dropping; whitened SVD beats plain SVD; full rank is exact
  3. database build -> disk -> reload round trip (incl. --resume / --overwrite behaviour)
  4. HybridLinear (prune / svd) equals the explicit dense reconstruction
  5. KL fitness: ~0 for the dense config, grows with compression
  6. the (1+lambda) search keeps the MAC budget exactly and never gets worse
  7. a saved result re-applies to the model with identical fitness
  8. both command-line tools work end to end (with a tiny local tokenizer)
"""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import algorithm as alg
from . import database as dbm
from . import qwen_model as qm
from transformers import Qwen2Config, Qwen2ForCausalLM

HERE = Path(__file__).resolve().parent


def ok(msg):
    print(f"  PASS  {msg}", flush=True)


# --------------------------------------------------------------------------
# Reference implementations: the ORIGINAL numpy code from the demo version
# --------------------------------------------------------------------------
def ref_obs_snapshots(W, H, targets):
    d_in = W.shape[1]
    W = W.copy()
    Hinv = np.linalg.inv(H)
    alive = np.ones(d_in, dtype=bool)
    targets = set(int(t) for t in targets)
    snaps = {}
    for step in range(1, max(targets) + 1):
        diag = np.diag(Hinv).copy()
        sal = np.full(d_in, np.inf)
        sal[alive] = (W[:, alive] ** 2).sum(0) / diag[alive]
        j = int(np.argmin(sal))
        row = Hinv[j, :] / Hinv[j, j]
        W -= np.outer(W[:, j], row)
        W[:, j] = 0.0
        Hinv -= np.outer(Hinv[:, j], Hinv[j, :]) / Hinv[j, j]
        Hinv[j, :] = 0.0
        Hinv[:, j] = 0.0
        alive[j] = False
        if step in targets:
            snaps[step] = W.copy()
    return snaps


def ref_whitened_svd_reconstruct(W, H, r):
    L = np.linalg.cholesky(H)
    U, S, Vt = np.linalg.svd(W @ L, full_matrices=False)
    Wr = (U[:, :r] * S[:r]) @ Vt[:r]
    return np.linalg.solve(L.T, Wr.T).T


# --------------------------------------------------------------------------
# Tiny model + data
# --------------------------------------------------------------------------
def make_tiny_model(vocab=256, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      initializer_range=0.15, tie_word_embeddings=True)   # larger init -> non-trivial logits
    return Qwen2ForCausalLM(cfg).eval().requires_grad_(False)


def make_calib(vocab=256, seq=32, n_cov=24, n_eval=8, n_test=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = lambda n: torch.randint(0, vocab, (n, seq), generator=g, dtype=torch.int32)
    return {"cov": f(n_cov), "eval": f(n_eval), "test": f(n_test)}


def run_cli(args, cwd=HERE):
    p = subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:])
        raise SystemExit(f"command failed: {' '.join(args)}")
    return p.stdout


def main():
    tmp = Path(tempfile.mkdtemp(prefix="evohybrid_smoke_"))
    model = make_tiny_model()
    calib = make_calib()

    # ---------------------------------------------------------------- 1, 2
    print("[1-2] operator numerics")
    handles = qm.discover_modules(model)
    assert len(handles) == 9 and handles[0].spec.name == "L0.down_proj"
    lin = {h.spec.name: h.linear for h in handles}
    Hc = qm.collect_hessians(model, lin, calib["cov"], batch_size=8, device="cpu")
    He = qm.collect_hessians(model, lin, calib["eval"], batch_size=8, device="cpu")
    W32 = lin["L0.down_proj"].weight.detach()
    W64 = W32.double()
    H64 = dbm.damped_hessian(Hc["L0.down_proj"], 0.01)           # float64
    n_rm = [3, 10, 38, 64]
    mine = dbm.obs_prune_snapshots(W64, H64, n_rm)               # float64 -> exact comparison
    ref = ref_obs_snapshots(W64.numpy(), H64.numpy(), n_rm)
    for n in n_rm:
        keep, Wk = mine[n]
        full = torch.zeros_like(W64)
        full[:, keep] = Wk
        assert len(keep) == 128 - n
        assert np.allclose(full.numpy(), ref[n], atol=1e-8), f"OBS mismatch at {n}"
    ok("OBS pruning (torch) == original NumPy reference at 4 sparsities")

    A, B = dbm.whitened_svd_factors(W64, H64)
    for r in (5, 20, 64):
        assert np.allclose((A[:, :r] @ B[:r]).numpy(), ref_whitened_svd_reconstruct(W64.numpy(), H64.numpy(), r), atol=1e-8)
    ok("whitened SVD (A[:, :r] @ B[:r]) == original NumPy reconstruct at 3 ranks")
    He32 = ((He["L0.down_proj"] + He["L0.down_proj"].t()) / 2)
    assert dbm.relative_output_error(W32, (A @ B).float(), He32) < 1e-6
    ok("full-rank whitened SVD reconstructs W exactly")

    n = 38
    keep, Wk = dbm.obs_prune_snapshots(W32, H64, [n])[n]
    obs_hat = torch.zeros_like(W32)
    obs_hat[:, keep] = Wk
    energy = (W32 ** 2).sum(0) * Hc["L0.down_proj"].diagonal()
    drop = energy.argsort()[:n]
    naive = W32.clone()
    naive[:, drop] = 0
    e_obs, e_naive = dbm.relative_output_error(W32, obs_hat, He32), dbm.relative_output_error(W32, naive, He32)
    assert e_obs < e_naive
    ok(f"OBS error {e_obs:.4f} < naive column drop {e_naive:.4f} (held-out data, 30% pruned)")
    r = 40
    U, S, Vt = torch.linalg.svd(W32.double(), full_matrices=False)
    plain = ((U[:, :r] * S[:r]) @ Vt[:r]).float()
    e_w = dbm.relative_output_error(W32, (A[:, :r] @ B[:r]).float(), He32)
    e_p = dbm.relative_output_error(W32, plain, He32)
    assert e_w < e_p
    ok(f"whitened SVD error {e_w:.4f} < plain SVD {e_p:.4f} (rank {r})")

    # ---------------------------------------------------------------- 3
    print("[3] database build / reload / resume")
    grid = alg.LevelGrid(0.05, 18)
    db = dbm.build_database(model, calib, str(tmp / "db"), model_id="tiny-random", grid=grid,
                            device="cpu", store_dtype="float32", log=lambda *_: None,
                            calib_meta={"source": "random", "seed": 0})
    db2 = dbm.HybridDatabase(str(tmp / "db"))
    assert [s.name for s in db2.specs] == [h.spec.name for h in handles]
    assert len(db2.ladders[0]) == 1 + 18 + 18 and len(db2.ladders[2]) == 1 + 18       # down_proj / q_proj
    e = db2.entry("L1.o_proj", "svd", 6)
    p = db2.payload("L1.o_proj", "svd", 6)
    assert p["A"].shape == (64, e.param) and p["B"].shape == (e.param, 64)
    e = db2.entry("L2.down_proj", "prune", 9)
    p = db2.payload("L2.down_proj", "prune", 9)
    assert p["idx"].shape == (e.param,) and p["weight"].shape == (64, e.param)
    assert all(l[("dense", 0)].proxy_error == 0 for l in db2.ladders)
    assert db2.ladders[0][("prune", 12)].proxy_error > db2.ladders[0][("prune", 2)].proxy_error > 0
    db2.check_model(model)
    assert db2.load_calibration()["eval"].shape == (8, 32)
    ok("manifest + 9 module files written, reloaded, shapes and ladder consistent")

    # resume: remove one module's "done" marker -> only that module is rebuilt; mismatched config rejected
    (tmp / "db" / "modules" / "L1.o_proj.json").unlink()
    logs = []
    dbm.build_database(model, calib, str(tmp / "db"), model_id="tiny-random", grid=grid, device="cpu",
                       store_dtype="float32", resume=True, log=logs.append,
                       calib_meta={"source": "random", "seed": 0})
    assert sum("] L" in str(x) for x in logs) == 1, logs
    try:
        dbm.build_database(model, calib, str(tmp / "db"), model_id="tiny-random", grid=alg.LevelGrid(0.10, 9),
                           device="cpu", resume=True, log=lambda *_: None, calib_meta={"source": "random", "seed": 0})
        raise AssertionError("config mismatch not detected")
    except ValueError:
        pass
    try:
        dbm.build_database(model, calib, str(tmp / "db"), model_id="tiny-random", device="cpu", log=lambda *_: None)
        raise AssertionError("existing db silently overwritten")
    except FileExistsError:
        pass
    ok("--resume rebuilds only the missing module; config mismatch / existing db are refused")

    # ---------------------------------------------------------------- 4
    print("[4] HybridLinear == explicit reconstruction")
    db = dbm.HybridDatabase(str(tmp / "db"))
    comp = qm.ModelCompressor(model, db.specs, db.hf_paths)
    x = torch.randn(2, 5, 64)
    q = comp.layers[db.index["L0.q_proj"]]
    e = db.entry("L0.q_proj", "prune", 6)
    p = db.payload("L0.q_proj", "prune", 6)
    Wfull = torch.zeros(64, 64)
    Wfull[:, p["idx"].long()] = p["weight"]
    q.set_prune(p["idx"].long(), p["weight"])
    assert torch.allclose(q(x), F.linear(x, Wfull, q.base.bias), atol=1e-5)
    assert q.base.bias is not None
    o = comp.layers[db.index["L1.o_proj"]]
    p = db.payload("L1.o_proj", "svd", 8)
    o.set_svd(p["A"].contiguous(), p["B"].contiguous())
    assert torch.allclose(o(x), F.linear(x, p["A"] @ p["B"]), atol=1e-5)
    q.set_dense(); o.set_dense()
    assert torch.allclose(q(x), F.linear(x, q.base.weight, q.base.bias))
    ok("prune (with q_proj bias) and svd layers match the dense equivalent; dense mode untouched")

    # ---------------------------------------------------------------- 5
    print("[5] KL fitness")
    comp.set_dense()
    fit = qm.KLFitness(model, comp, db, calib["eval"].long(), batch_size=4, cache_device="cpu")
    dense = [l[("dense", 0)] for l in db.ladders]
    assert fit.noise_floor < 1e-4, fit.noise_floor

    def uniform(level, op):
        return [db.ladders[i][(op if op in db.specs[i].allowed_ops else "prune", level)] for i in range(len(db.specs))]

    kl_lo, kl_hi = fit(uniform(2, "prune")), fit(uniform(12, "prune"))
    kl_svd = fit(uniform(8, "svd"))
    assert abs(fit(dense)) < 1e-4
    assert 5 * fit.noise_floor < kl_lo < kl_hi and kl_svd > 0
    ok(f"KL(dense)={fit(dense):.1e} (floor {fit.noise_floor:.1e}); prune 10%: {kl_lo:.4f} < prune 60%: {kl_hi:.4f}; svd 40%: {kl_svd:.4f}")

    # ---------------------------------------------------------------- 6
    print("[6] search")
    problem = alg.SearchProblem(db.specs, db.ladders, db.grid, 0.30)
    res = alg.evolve(problem, fit, generations=8, lam=6, seed=0)
    problem.check_budget(res.best)
    assert res.best_fitness <= res.history[0] + 1e-12
    assert all(b <= a + 1e-12 for a, b in zip(res.history, res.history[1:]))      # elitist: never worse
    red = problem.realised_reduction(res.best)
    assert 0.25 < red < 0.36
    ok(f"budget exact; fitness {res.history[0]:.4f} -> {res.best_fitness:.4f} in {res.generations_run} gens "
       f"({res.n_unique_evals} evals); realised MAC reduction {red:.2%}")

    # ---------------------------------------------------------------- 7
    print("[7] save -> reload -> re-apply")
    out = alg.result_to_dict(problem, res, {"strategy": "hybrid"})
    (tmp / "res.json").write_text(json.dumps(out))
    entries = alg.entries_from_result(str(tmp / "res.json"), db)
    comp.set_dense()
    assert abs(fit(entries) - res.best_fitness) < 1e-6
    db.preload("cpu")                                                  # in-memory payloads == lazy disk reads
    comp.set_dense()
    assert abs(fit(entries) - res.best_fitness) < 1e-6
    ppl_dense = (comp.set_dense(), qm.perplexity(model, calib["test"]))[1]
    comp.apply(entries, db)
    ppl_best = qm.perplexity(model, calib["test"])
    comp.set_dense()
    assert np.isfinite(ppl_best) and np.isfinite(ppl_dense)
    ok("result JSON re-applies with identical fitness (lazy and preloaded payloads agree); perplexity runs")

    proxy = alg.evolve(problem, lambda es: float(sum(e.proxy_error for e in es)), generations=10, lam=8, seed=1)
    assert proxy.best_fitness <= proxy.history[0]
    ok("proxy fitness path works (no model forward needed)")
    comp.restore()

    # ---------------------------------------------------------------- 8
    print("[8] command-line tools (tiny local tokenizer + model, bf16 on CPU)")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    rnd = random.Random(0)
    words = ["".join(rnd.choice("abcdefghij") for _ in range(rnd.randint(2, 6))) for _ in range(120)]
    text = " ".join(rnd.choice(words) for _ in range(6000))
    (tmp / "corpus.txt").write_text(text)
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator([text], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>")
    mdir = tmp / "tiny_model"
    fast.save_pretrained(mdir)
    make_tiny_model(vocab=len(fast)).save_pretrained(mdir)

    out_build = run_cli(["-m", "evohybrid.database", "build", "--model", str(mdir), "--out", str(tmp / "db_cli"),
                         "--calib", str(tmp / "corpus.txt"), "--seq-len", "32", "--n-cov", "24",
                         "--n-eval", "8", "--n-test", "4", "--device", "cpu", "--dtype", "bfloat16"])
    assert "Wrote" in out_build and "svd@L6" in out_build
    info = run_cli(["-m", "evohybrid.database", "info", "--db", str(tmp / "db_cli")])
    assert "mean layer-wise relative error" in info and "9 modules" in info
    out_search = run_cli(["-m", "evohybrid.algorithm", "--db", str(tmp / "db_cli"), "--target", "0.30",
                          "--generations", "4", "--lam", "4", "--eval-seqs", "8", "--eval-seq-len", "32",
                          "--device", "cpu", "--dtype", "bfloat16", "--log-every", "2",
                          "--out", str(tmp / "cli_result.json")])
    r = json.loads((tmp / "cli_result.json").read_text())
    assert r["status"] == "done" and r["best"]["fitness"] <= r["uniform"]["fitness"] + 1e-12
    assert set(r["test_perplexity"]) == {"dense", "uniform start", "search best"}
    assert "Best allocation" in out_search and "perplexity" in out_search
    run_cli(["-m", "evohybrid.algorithm", "--db", str(tmp / "db_cli"), "--fitness", "proxy", "--strategy", "svd",
             "--generations", "5", "--lam", "4", "--no-final-eval", "--out", str(tmp / "proxy_result.json")])
    assert json.loads((tmp / "proxy_result.json").read_text())["fitness"] == "proxy"
    ok("`database.py build/info` and `algorithm.py` (kl and proxy modes) run end to end")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()