import os

import pytest
import torch

from evohybrid import contract, evaluate as ev
from evohybrid.adapters import qwen as qm
from evohybrid.adapters.base import BlockEntry
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

pytestmark = pytest.mark.slow

# The loader requires format 3 (C80), so the real-checkpoint gates run against the
# rebuilt 0.5B probe database; point EVOHYBRID_TEST_DB elsewhere to reuse another build.
DB = os.environ.get("EVOHYBRID_TEST_DB", "outputs/databases/qwen05_probe_v4")
CONFIG = os.environ.get("EVOHYBRID_TEST_CONFIG", "configs/qwen05_probe.json")


@pytest.fixture(scope="module")
def db():
    import os
    if not os.path.exists(DB + "/manifest.json"):
        pytest.skip("smoke database not built")
    return HybridDatabase(DB)


def test_manifest_and_blocks(db):
    assert db.manifest["format_version"] == 3
    assert len(db.blocks) == 2 * db.dims.layers
    assert db.dims == contract.KNOWN_DIMS[db.manifest["model"]["id"]]
    assert db.manifest["accounting"]["whole_model_macs"] == db.dims.whole_model
    assert db.manifest["accounting"]["target_blocks_macs"] == db.dims.target_blocks_macs
    assert db.manifest["accounting"]["lm_head_macs"] == db.dims.lm_head
    for b in db.blocks:
        for e in db.candidates(b.name):
            assert e.actual_macs <= e.base_macs
    # Rungs are strictly increasing in realized block reduction.
    for b in db.blocks:
        vals = sorted((e.rung, e.block_reduction) for e in db.candidates(b.name) if e.operator == "prune")
        assert all(v2 > v1 for (_, v1), (_, v2) in zip(vals, vals[1:]))


def test_payload_macs_match_stored(db):
    d = db.dims
    for b in db.blocks:
        for e in db.candidates(b.name):
            if e.operator == "dense":
                continue
            p = db.payload(b.name, e.operator, e.rung)
            if b.block_type == "mlp" and e.operator == "prune":
                actual = (p["gate_weight"].shape[0] * d.hidden + p["up_weight"].shape[0] * d.hidden
                          + d.hidden * p["down_weight"].shape[1])
            elif b.block_type == "attention" and e.operator == "prune":
                actual = (p["q_weight"].shape[0] * d.hidden + d.hidden * p["o_weight"].shape[1]
                          + 2 * d.kv_heads * d.head_dim * d.hidden)
            elif b.block_type == "attention":
                r = e.params["rank"]
                actual = 2 * r * (d.hidden + d.q_heads * d.head_dim) + 2 * d.kv_heads * d.head_dim * d.hidden
            else:
                r = e.params["rank"]
                actual = 3 * r * (d.intermediate + d.hidden)
            assert actual == e.actual_macs


def test_switch_table_pairing(db):
    for key, row in db.switch_table.items():
        if row["max_pair_delta"] is None:
            continue
        assert row["pairing_ok"], key
        block = db.dims.attention_block if key[0] == "attention" else db.dims.mlp_block
        assert row["max_pair_delta"] / block <= 0.001


def test_storage_prediction_within_ten_percent(db):
    pred = db.manifest["predicted_storage"]["total_bytes"]
    written = db.manifest["written_bytes"]
    assert abs(written - pred) / pred <= 0.10


def test_dense_and_block_round_trip(db):
    cfg = load_config(CONFIG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"])
    adapter = qm.Qwen2Adapter(model, cfg)
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    db.preload("cpu")
    ids = torch.randint(0, 1000, (1, 8), device=device)
    dense_entries = [BlockEntry(b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
                     for b in db.blocks]
    compressor.set_dense()
    with torch.no_grad():
        ref = model(input_ids=ids, use_cache=False).logits.float()
    compressor.apply(dense_entries, db)
    with torch.no_grad():
        got = model(input_ids=ids, use_cache=False).logits.float()
    assert torch.equal(ref, got)

    for b in db.blocks:
        for op in ("prune", "svd"):
            entries = list(dense_entries)
            entries[db.index[b.name]] = db.entry(b.name, op, 1)
            compressor.apply(entries, db)
            with torch.no_grad():
                out = model(input_ids=ids, use_cache=False).logits.float()
            assert torch.isfinite(out).all()

    splits = db.load_calibration()
    dense_test = ev.evaluate_test(model, compressor, dense_entries, splits["test"][:2],
                                  db=db, context_len=64, batch_size=1)
    assert dense_test["kl"] <= 1e-6
    assert abs(dense_test["ppl"] - dense_test["dense_ppl"]) / dense_test["dense_ppl"] <= 1e-4
    compressor.set_dense()
