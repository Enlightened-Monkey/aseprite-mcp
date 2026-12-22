"""Learned detector wrapper: loading errors, shapes, GPU/CPU choice, and re-ranking fixes (procedural data, CPU)."""
import subprocess
import sys

import numpy as np
import pytest

from aseprite_mcp.ai import detector as X
from aseprite_mcp.pixelart.fixes import make_fix

RED = (200, 40, 40, 255)


def _fix(step, conf, *xy):
    return make_fix(step, "r", conf, [(x, y, RED) for x, y in xy])


def _det(prob, threshold=1.0):
    prob = np.asarray(prob, np.float32)
    return X.Detection(prob, np.zeros(prob.shape, np.uint8), prob, threshold)


def test_importing_the_detector_does_not_import_torch():
    r = subprocess.run([sys.executable, "-c", "import sys, aseprite_mcp.ai.detector; print('torch' in sys.modules)"],
                       capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "False"


def test_load_failures_say_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.delenv(X.ENV, raising=False)
    with pytest.raises(X.DetectorUnavailable, match=r"^Failed: no detector checkpoint.*ASEPRITE_MCP_DETECTOR"):
        X.load()
    with pytest.raises(X.DetectorUnavailable, match=r"^Failed: detector checkpoint not found"):
        X.load(tmp_path / "nope.pt")
    (tmp_path / "bad.pt").write_bytes(b"not a checkpoint")
    pytest.importorskip("torch")
    with pytest.raises(X.DetectorUnavailable, match=r"^Failed: .*bad.pt is not a usable detector checkpoint"):
        X.load(tmp_path / "bad.pt")
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    with pytest.raises(X.DetectorUnavailable, match=r"^Failed: the learned detector needs torch"):
        X.load(tmp_path / "bad.pt")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from aseprite_mcp.ai.defectnet import DefectNet
    p = tmp_path_factory.mktemp("ck") / "m.pt"
    torch.save({"model": DefectNet().state_dict(), "threshold": 0.4}, p)
    return p


def test_detect_shapes_ranges_and_env(ckpt, monkeypatch):
    monkeypatch.setenv(X.ENV, str(ckpt))
    img = np.zeros((11, 17, 4), np.uint8)
    img[3:8, 4:12] = RED
    d = X.detect(img)
    assert d.prob.shape == d.cls.shape == d.line.shape == (11, 17)
    assert 0 <= d.prob.min() and d.prob.max() <= 1 and d.cls.min() >= 1 and d.cls.max() < len(X.CLASSES)
    assert d.threshold == pytest.approx(0.4) and d.mask().dtype == bool
    assert X.detect(img[..., :3]).prob.shape == (11, 17)  # RGB works too
    assert X.load() is X.load(ckpt)  # cached
    with pytest.raises(ValueError):
        X.detect(np.zeros((5, 5), np.uint8))


def test_device_choice(ckpt, monkeypatch):
    torch = pytest.importorskip("torch")
    det = X.load(ckpt, device="cpu")
    assert det._pick_device(10**9) == "cpu"  # forced
    det = X.Detector(det.model, 0.5)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (100 * 2**20, 2**34))
    assert det._pick_device(64 * 64) == "cpu"  # not enough free memory
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8 * 2**30, 2**34))
    assert det._pick_device(64 * 64) == "cuda"
    assert det._pick_device(10**9) == "cpu"  # a gigapixel image does not fit


def test_as_scores_ranks_by_model_and_documents_formula():
    p = np.zeros((4, 4), np.float32)
    p[0, 0], p[1, 1:3] = 0.1, (0.9, 0.7)
    sure_but_clean = _fix("a", 0.9, (0, 0))
    unsure_but_damaged = _fix("b", 0.6, (1, 1), (2, 1))
    out = X.as_scores(None, [sure_but_clean, unsure_but_damaged], _det(p))
    assert [f.step for f in out] == ["b", "a"]
    assert out[0].confidence == pytest.approx(0.6 ** 0.5 * 0.8 ** 0.5)
    assert out[1].confidence == pytest.approx(0.9 ** 0.5 * 0.1 ** 0.5) and "[model 0.10]" in out[1].reason
    assert all(0 <= f.confidence <= 1 for f in out) and out[0].pixels == unsure_but_damaged.pixels
    assert [f.step for f in X.as_scores(None, [sure_but_clean, unsure_but_damaged], _det(p), weight=0)] == ["a", "b"]
    assert X.as_scores(None, [], _det(p)) == []
    with pytest.raises(ValueError):
        X.as_scores(None, [sure_but_clean], _det(p), weight=2)


def test_as_scores_scales_the_probability_by_the_detector_threshold():
    out = X.as_scores(None, [_fix("a", 0.9, (0, 0)), _fix("b", 0.9, (1, 1))], _det([[0.6, 0], [0, 0.2]], threshold=0.5))
    assert out[0].confidence == pytest.approx(0.9 ** 0.5)  # 0.6 >= threshold: model score 1
    assert out[1].confidence == pytest.approx(0.9 ** 0.5 * 0.4 ** 0.5)  # 0.2 / 0.5


def test_as_scores_ignores_pixels_outside_the_image():
    out = X.as_scores(None, [_fix("a", 0.8, (1, 1), (9, 9))], _det(np.full((3, 3), 0.5)))
    assert out[0].confidence == pytest.approx(0.8 ** 0.5 * 0.5 ** 0.5)
    assert X.as_scores(None, [_fix("a", 0.8, (9, 9))], _det(np.ones((3, 3))))[0].confidence == 0


def test_as_scores_runs_the_model_end_to_end(ckpt):
    img = np.zeros((9, 9, 4), np.uint8)
    img[2:7, 2:7] = RED
    out = X.as_scores(img, [_fix("a", 0.7, (3, 3)), _fix("b", 0.7, (0, 0))], X.load(ckpt))
    assert {f.step for f in out} == {"a", "b"} and all("[model " in f.reason for f in out)
