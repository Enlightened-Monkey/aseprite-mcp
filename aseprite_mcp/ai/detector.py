"""Learned damage detector: a small U-Net that says, per pixel, how likely it is damaged.

    det = load()                       # checkpoint from $ASEPRITE_MCP_DETECTOR, or load("path/to/best.pt")
    d = det.detect(rgba)               # d.prob (H, W) float32 damage probability, d.cls (H, W) class index
    ranked = as_scores(rgba, fixes)    # rule-based Fix proposals re-ranked by the model

Intended use: the rule-based steps PROPOSE fixes, the model RANKS them. On its own the
model is a weak editor (see training/evaluate.py for its test-pair numbers); as a second
opinion on where the damage is, it is cheap.

Requires the "ai" extra (torch). torch is imported only inside functions, so importing
this module is free; `load` raises DetectorUnavailable with a message starting
"Failed: " when torch or the checkpoint is missing. Runs on CPU; uses the GPU for a
call only when its free memory covers the estimated need.
"""
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..pixelart.fixes import Fix

ENV = "ASEPRITE_MCP_DETECTOR"
# Class index -> name; index 0 means "none", 1..12 are the injected defect kinds the model was trained on.
CLASSES = ("none", "wobble", "jaggies", "l_corners", "thick_line", "gaps", "specks", "outer_halo", "aa_band",
           "near_dup_colours", "sketch_double", "ragged_edge", "mixed_blacks")
# Peak GPU memory measured at about 1.2 KiB per pixel; ask for twice that plus headroom for the CUDA context.
GPU_BYTES_PER_PX, GPU_HEADROOM = 2 * 1536, 600 * 2**20


class DetectorUnavailable(RuntimeError):
    """torch or the checkpoint is missing or unusable; str(e) starts with "Failed: " and is safe to return from a tool."""


@dataclass(frozen=True)
class Detection:
    prob: np.ndarray  # (H, W) float32, probability that the pixel is damaged
    cls: np.ndarray  # (H, W) uint8, most likely defect class (CLASSES) whether or not the pixel is flagged
    line: np.ndarray  # (H, W) float32, probability that the pixel belongs to a line
    threshold: float  # F1-best cut-off for `prob` chosen on validation data

    def mask(self, threshold: float | None = None) -> np.ndarray:
        return self.prob >= (self.threshold if threshold is None else threshold)


class Detector:
    def __init__(self, model, threshold: float, device: str | None = None):
        self.model, self.threshold, self.device = model.eval(), float(threshold), device

    def _pick_device(self, n_px: int) -> str:
        import torch
        if self.device or not torch.cuda.is_available():
            return self.device or "cpu"
        free, _ = torch.cuda.mem_get_info()
        return "cuda" if free > n_px * GPU_BYTES_PER_PX + GPU_HEADROOM else "cpu"

    def _forward(self, x, dev: str):
        import torch
        self.model.to(dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            return self.model(x.to(dev)).float().cpu()

    def detect(self, img: np.ndarray) -> Detection:
        """RGBA uint8 (H, W, 4) (RGB is accepted too) -> Detection. The whole image goes through at once."""
        import torch
        img = np.asarray(img)
        if img.ndim != 3 or img.shape[2] not in (3, 4) or min(img.shape[:2]) < 1:
            raise ValueError("img must be an (H, W, 3 or 4) array")
        if img.shape[2] == 3:
            img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
        img = np.where(img[..., 3:4] > 0, img, 0).astype(np.uint8)  # transparent = (0,0,0,0), as in training
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
        dev = self._pick_device(img.shape[0] * img.shape[1])
        try:
            out = self._forward(x, dev)
        except torch.cuda.OutOfMemoryError:  # someone else took the GPU meanwhile
            torch.cuda.empty_cache()
            out = self._forward(x, "cpu")
        if dev == "cuda":
            torch.cuda.empty_cache()
        o = out[0]
        return Detection(torch.sigmoid(o[0]).numpy(), (o[2:-1].argmax(0) + 1).numpy().astype(np.uint8),
                         torch.sigmoid(o[-1]).numpy(), self.threshold)


_cache: dict[tuple, Detector] = {}


def load(path: str | os.PathLike | None = None, device: str | None = None) -> Detector:
    """Detector from a training checkpoint (`path`, else $ASEPRITE_MCP_DETECTOR). device: None = auto, "cpu" or "cuda"."""
    path = path or os.environ.get(ENV)
    if not path:
        raise DetectorUnavailable(f"Failed: no detector checkpoint; pass a path or set {ENV} to a trained .pt file")
    p = Path(path).expanduser()
    if not p.is_file():
        raise DetectorUnavailable(f"Failed: detector checkpoint not found: {p}")
    try:
        import torch
    except ImportError:
        raise DetectorUnavailable("Failed: the learned detector needs torch; install with: pip install aseprite-mcp[ai]") from None
    key = (str(p.resolve()), p.stat().st_mtime_ns, device)
    if key not in _cache:
        from .defectnet import DefectNet
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            model = DefectNet()
            model.load_state_dict(ck["model"])
            threshold = ck["threshold"]
        except Exception as e:  # unreadable file, wrong architecture, missing keys: one clear message
            raise DetectorUnavailable(f"Failed: {p} is not a usable detector checkpoint ({type(e).__name__}: {e})") from None
        _cache.clear()  # one checkpoint at a time
        _cache[key] = Detector(model, threshold, device)
    return _cache[key]


def detect(img: np.ndarray, path: str | os.PathLike | None = None) -> Detection:
    return load(path).detect(img)


def as_scores(img: np.ndarray, fixes: list[Fix], detector: Detector | Detection | None = None, weight: float = 0.5) -> list[Fix]:
    """Re-rank rule-based fixes by the model: the same fixes, new confidence, best first.

    model score m = min(1, mean damage probability over the fix's pixels / detector threshold),
    so a fix sitting on pixels the model would flag (p at or above its F1-best threshold) scores 1;
    new confidence = rule ** (1 - weight) * m ** weight   (geometric blend, in [0, 1]).

    Geometric on purpose: a fix needs BOTH the rule and the model to be confident, so a
    proposal on pixels the model thinks are clean sinks even when the rule is sure. With
    weight 0.5 a rule 0.9 on m 0.1 gives 0.30, a rule 0.6 on m 1.0 gives 0.77. weight 0
    keeps the rule order, 1 ranks by the model alone. Dividing by the threshold keeps the
    scale of the rules' confidences: raw probabilities are low (mean 0.1-0.2 even on damaged art)
    and would push every fix below an automatic mode's 0.8 cut. The reason gains " [model 0.xx]".
    `detector` may be a Detector, a ready Detection (several rankings of one image), or
    None (load() from $ASEPRITE_MCP_DETECTOR).
    """
    if not 0 <= weight <= 1:
        raise ValueError("weight must be between 0 and 1")
    if not fixes:
        return []
    d = detector if isinstance(detector, Detection) else (detector or load()).detect(img)
    h, w = d.prob.shape
    out = []
    for f in fixes:
        xy = np.array([(x, y) for x, y, _ in f.pixels if 0 <= x < w and 0 <= y < h]).reshape(-1, 2)
        m = min(1.0, float(d.prob[xy[:, 1], xy[:, 0]].mean()) / d.threshold) if len(xy) else 0.0
        out.append(replace(f, confidence=f.confidence ** (1 - weight) * m ** weight, reason=f"{f.reason} [model {m:.2f}]"))
    return sorted(out, key=lambda f: -f.confidence)
