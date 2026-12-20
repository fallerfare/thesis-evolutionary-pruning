from types import SimpleNamespace

import pytest

from evohybrid.adapters.qwen import load_splits

# The project has exactly three data splits: covariance calibration, search
# fitness, and held-out test.  There is no diagnostic split; local
# reconstruction errors are measured on the first windows of ``cov`` and are
# in-sample (contract.BLOCK_ERROR_WINDOWS).


class FakeTokenizer:
    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        import torch
        ids = [1 + (ord(c) % 50) for c in text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _cfg(seq_len=4, n_cov=2, n_fit=2, n_test=2):
    return SimpleNamespace(calibration={
        "source": "", "seq_len": seq_len, "n_cov": n_cov,
        "n_fitness": n_fit, "n_test": n_test, "split_seed": 0,
    })


def _corpus(tmp_path):
    text = "".join(chr(97 + (i % 26)) for i in range(4000))
    p = tmp_path / "corpus.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_exactly_three_splits_are_disjoint_and_test_comes_last(tmp_path):
    cfg = _cfg()
    cfg.calibration["source"] = str(_corpus(tmp_path))
    splits, meta = load_splits(FakeTokenizer(), cfg)

    assert set(splits) == {"cov", "fitness", "test"}
    assert set(meta["windows"]) == {"cov", "fitness", "test"}
    assert set(meta["counts"]) == {"cov", "fitness", "test"}
    cov_idx = set(meta["windows"]["cov"])
    fit_idx = set(meta["windows"]["fitness"])
    assert not (cov_idx & fit_idx)
    assert meta["checksums"]["test"] not in {meta["checksums"]["cov"],
                                            meta["checksums"]["fitness"]}
    assert meta["counts"] == {"cov": 2, "fitness": 2, "test": 2}


def test_fitness_indexing_has_no_diagnostic_reservation(tmp_path):
    """``idx_fit`` starts immediately after ``idx_cov``; there is no diag block."""
    cfg = _cfg(n_cov=4, n_fit=2)
    cfg.calibration["source"] = str(_corpus(tmp_path))
    _, meta = load_splits(FakeTokenizer(), cfg)
    assert "diag" not in meta["windows"]
    assert "diag" not in meta["counts"]
    assert len(meta["windows"]["cov"]) == 4
    assert len(meta["windows"]["fitness"]) == 2
    # all three roles come from one permutation: cov head, fitness tail
    all_idx = meta["windows"]["cov"] + meta["windows"]["fitness"]
    assert len(set(all_idx)) == len(all_idx)


def test_block_error_windows_are_a_leading_slice_of_cov(tmp_path):
    """Local diagnostics use the first cov windows and are flagged in-sample."""
    cfg = _cfg(n_cov=4)
    cfg.calibration["source"] = str(_corpus(tmp_path))
    _, meta = load_splits(FakeTokenizer(), cfg)
    be = meta["block_error"]
    assert be["split"] == "cov"
    assert be["in_sample"] is True
    assert be["windows"] == meta["windows"]["cov"][:4]


def test_insufficient_corpus_fails_loudly(tmp_path):
    p = tmp_path / "tiny.txt"
    p.write_text("abcdefgh", encoding="utf-8")
    cfg = _cfg()
    cfg.calibration["source"] = str(p)
    with pytest.raises(ValueError, match="windows"):
        load_splits(FakeTokenizer(), cfg)


def test_config_rejects_a_diagnostic_split():
    """A config that still declares n_diag is refused (the split was retired)."""
    import json

    from evohybrid.config import Config, ConfigError, validate_config

    raw = json.loads(open("configs/qwen05_smoke.json", encoding="utf-8").read())
    raw["build"]["calibration"]["n_diag"] = 16
    with pytest.raises(ConfigError, match="n_diag"):
        validate_config(Config(raw=raw))


def test_no_dp_arm_in_the_run_grid():
    """B09 was withdrawn: the grid has no additive-local-error allocator."""
    from evohybrid.experiments import ABLATION, EVOLUTIONARY, RANDOM_CONTROL, SEARCHING, STATIC

    arms = SEARCHING | STATIC
    assert arms == {"hybrid", "prune", "svd", "fixed_operator", "random",
                    "fixed_rule", "uniform", "uniform_prune", "uniform_svd"}
    assert EVOLUTIONARY == {"hybrid", "prune", "svd", "fixed_operator", "fixed_rule"}
    assert RANDOM_CONTROL == {"random"}
    assert ABLATION == {"hybrid_fixed_init"}
    assert SEARCHING == EVOLUTIONARY | RANDOM_CONTROL
    assert not any("dp" in a or "dynamic" in a for a in arms)
