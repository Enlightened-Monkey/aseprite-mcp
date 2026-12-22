import json
from dataclasses import asdict

import numpy as np
import pytest

from aseprite_mcp.pixelart import fixes as F

RED, BLUE = (200, 40, 40, 255), (40, 40, 200, 255)


def _img():
    img = np.zeros((8, 8, 4), np.uint8)
    img[2:6, 1:4] = RED
    img[2:6, 4:7] = BLUE
    return img


def test_mask_limits_edits_to_the_element_and_free_air():
    mask = np.zeros((8, 8), bool)
    mask[2:6, 1:4] = True
    ctx = F.SpriteContext(_img(), mask)
    assert not ctx.opaque[3, 5]            # the other element is hidden
    assert ctx.contact[3, 3] and not ctx.contact[3, 1]
    assert ctx.editable[3, 1] and ctx.editable[0, 0]
    assert not ctx.editable[3, 3] and not ctx.editable[3, 5]
    got = F.collect(ctx, [lambda c: [F.make_fix("t", "ok", 1, [(1, 3, BLUE)]),
                                     F.make_fix("t", "foreign", 1, [(5, 3, RED)]),
                                     F.make_fix("t", "no-op", 1, [(2, 3, RED)])]])
    assert [f.reason for f in got] == ["ok"] and got[0].id == "t-1"


def test_apply_prefers_confidence_and_skips_overlaps():
    a = F.make_fix("a", "", 0.4, [(1, 2, BLUE)])
    b = F.make_fix("b", "", 0.9, [(1, 2, F.AIR), (2, 2, BLUE)])
    src = _img()
    out, applied, skipped = F.apply(src, [a, b])
    assert applied == [b] and skipped == [a]
    assert out[2, 1].tolist() == [0, 0, 0, 0] and src[2, 1].tolist() == list(RED)


def test_fix_is_json_safe_and_never_empty():
    fix = F.make_fix("a", "", np.float32(0.5), [(np.int64(1), np.int64(2), np.array(RED))])
    json.dumps(asdict(fix))
    assert fix.bbox == (1, 2, 2, 3)
    with pytest.raises(ValueError):
        F.make_fix("a", "", 1, [])
