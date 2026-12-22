"""Injected-defect regression tests: each check finds its defect and the
clean bases stay quiet."""
import numpy as np
import pytest

from aseprite_mcp.pixelart import cleanup as CL
from aseprite_mcp.pixelart import fixes as F
from aseprite_mcp.pixelart import linework as LW
from aseprite_mcp.pixelart import lint as L
from benchmarks import defects as D

PIXEL = ["l_corners", "jaggies", "gaps", "thick_line", "full_step_aa", "outer_aa", "colour_noise"]
TRAIT = ["mixed_blacks", "pillow", "dither_small"]


def _bad(base, defect):
    return D.DEFECTS[defect][0](D.BASES[base](), np.random.default_rng(7))


def _window(img, n=14):
    """An n x n window around the sprite's centre of mass."""
    ys, xs = np.nonzero(img[..., 3])
    y0 = int(np.clip(ys.mean() - n // 2, 0, max(0, img.shape[0] - n)))
    x0 = int(np.clip(xs.mean() - n // 2, 0, max(0, img.shape[1] - n)))
    return img[y0:y0 + n, x0:x0 + n]


@pytest.mark.parametrize("base", list(D.BASES))
def test_clean_bases_have_no_warnings(base):
    assert [i["check"] for i in L.lint(D.BASES[base]()) if i["severity"] == "warning"] == []


@pytest.mark.parametrize("base", list(D.BASES))
@pytest.mark.parametrize("defect", PIXEL + TRAIT)
def test_defect_is_reported(base, defect):
    bad, _ = _bad(base, defect)
    # The near-duplicate check compares every pair of colours, and noise makes
    # nearly every pixel a colour: lint a window of the noisy sprite, not all of it.
    if defect == "colour_noise":
        bad = _window(bad)
    found = {i["check"] for i in L.lint(bad)}
    assert found & set(D.DEFECTS[defect][1])


@pytest.mark.parametrize("base", list(D.BASES))
@pytest.mark.parametrize("defect", ["gaps", "colour_noise", "mixed_blacks"])
def test_cleanup_restores(base, defect):
    clean = D.BASES[base]()
    bad, mask = _bad(base, defect)
    fixed, _ = CL.cleanup(bad)
    assert (np.abs(fixed.astype(int) - clean)[mask].max(axis=-1) < 12).mean() >= 0.9


@pytest.mark.parametrize("base", list(D.BASES))
def test_full_step_aa_is_offered_and_repairs_when_applied(base):
    """Anti-aliasing that follows a whole step may be the artist's: default mode leaves it, a proposal repairs it."""
    clean = D.BASES[base]()
    bad, mask = _bad(base, "full_step_aa")
    assert (CL.cleanup(bad)[0][mask] == bad[mask]).all()
    fixes = [f for f in F.collect(F.SpriteContext(bad), [LW.propose_banding]) if any(mask[y, x] for x, y, _ in f.pixels)]
    covered = {(x, y): c for f in fixes for x, y, c in f.pixels if mask[y, x]}
    assert fixes and all(f.confidence < CL.MEDIUM for f in fixes) and len(covered) >= 0.5 * mask.sum()
    assert all(np.abs(np.array(c, int)[:3] - clean[y, x, :3]).max() < 12 for (x, y), c in covered.items())


@pytest.mark.parametrize("base", list(D.BASES))
@pytest.mark.parametrize("defect", ["thick_line"])
def test_style_fixes_only_in_thorough_mode(base, defect):
    bad, mask = _bad(base, defect)
    gentle, _ = CL.cleanup(bad)
    thorough, _ = CL.cleanup(bad, keep_details=False)
    changed = lambda a: (np.abs(a.astype(int) - bad).max(axis=-1) > 0)[mask].sum()
    assert changed(thorough) > changed(gentle)


@pytest.mark.parametrize("base", list(D.BASES))
def test_outer_aa_needs_thorough_mode(base):
    """A few loose light pixels outside the outline are likely, not sure: default mode leaves them."""
    clean = D.BASES[base]()
    bad, mask = _bad(base, "outer_aa")
    restored = lambda img: (np.abs(img.astype(int) - clean)[mask].max(axis=-1) < 12).mean()
    assert restored(CL.cleanup(bad)[0]) == 0
    assert restored(CL.cleanup(bad, keep_details=False)[0]) >= 0.9
