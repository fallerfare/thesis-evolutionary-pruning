from types import SimpleNamespace

import pytest

from evohybrid.adapters.qwen import load_splits


class FakeTokenizer:
    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        import torch
        ids = [1 + (ord(c) % 50) for c in text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _cfg(seq_len=4, n_cov=2, n_diag=2, n_fit=2, n_test=2):
    return SimpleNamespace(calibration={
        "source": "", "seq_len": seq_len, "n_cov": n_cov, "n_diag": n_diag,
        "n_fitness": n_fit, "n_test": n_test, "split_seed": 0,
    })


def test_splits_are_disjoint_and_test_comes_last(tmp_path):
    text = "".join(chr(97 + (i % 26)) for i in range(4000))
    p = tmp_path / "corpus.txt"
    p.write_text(text, encoding="utf-8")
    cfg = _cfg()
    cfg.calibration["source"] = str(p)
    splits, meta = load_splits(FakeTokenizer(), cfg)

    cov_idx = set(meta["windows"]["cov"])
    diag_idx = set(meta["windows"]["diag"])
    fit_idx = set(meta["windows"]["fitness"])
    assert not (cov_idx & diag_idx)
    assert not (cov_idx & fit_idx)
    assert not (diag_idx & fit_idx)
    assert meta["checksums"]["test"] not in {meta["checksums"]["cov"],
                                            meta["checksums"]["fitness"]}
    assert meta["counts"] == {"cov": 2, "diag": 2, "fitness": 2, "test": 2}


def test_insufficient_corpus_fails_loudly(tmp_path):
    p = tmp_path / "tiny.txt"
    p.write_text("abcdefgh", encoding="utf-8")
    cfg = _cfg()
    cfg.calibration["source"] = str(p)
    with pytest.raises(ValueError, match="windows"):
        load_splits(FakeTokenizer(), cfg)
