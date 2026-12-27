"""inspect_pixels on PNG files (no Aseprite needed)."""
import json

import numpy as np
from PIL import Image

from aseprite_mcp.tools import hygiene_tools as T
from conftest import BASE, run


def _png(name, img):
    path = f"{BASE}/{name}.png"
    Image.fromarray(img).save(path)
    return path


def _sprite(grey):
    img = np.zeros((24, 30, 4), np.uint8)
    img[2:22, 2:28] = (24, 8, 6, 255)
    img[3:21, 3:27] = (240, 165, 128, 255)
    img[3:21, 15:27] = (120, 66, 56, 255)
    if grey:
        img[10, 15] = (150, 138, 132, 255)
    return img


def test_inspect_pixels_fails_a_stray_and_passes_clean_art(tmp_path):
    bad = json.loads(run(T.inspect_pixels(_png("bad", _sprite(True)), output_path=str(tmp_path / "m" / "pic.png"))))
    assert bad["pass"] is False and bad["counts"]["stray_pixel"]["fix"] == 1
    assert bad["findings"][0]["pixels"] == [[15, 10]]
    assert Image.open(bad["picture"]).width > 30
    good = json.loads(run(T.inspect_pixels(_png("good", _sprite(False)), reference=_png("bad2", _sprite(True)))))
    assert good["pass"] is True and good["reference"]["fix"] == 1


def test_inspect_pixels_errors_are_messages():
    path = _png("e", _sprite(False))
    assert run(T.inspect_pixels(path, region="1,2,3")).startswith("Failed to inspect pixels")
    assert run(T.inspect_pixels(path, region="0,0,99,99")).startswith("Failed to inspect pixels")
    assert run(T.inspect_pixels(f"{BASE}/missing.png")).startswith("Failed to inspect pixels")
    open(f"{BASE}/corrupt.png", "wb").write(b"not an image")
    assert run(T.inspect_pixels(f"{BASE}/corrupt.png")).startswith("Failed to inspect pixels")
    blank = _png("blank", np.zeros((10, 10, 4), np.uint8))
    assert "nothing to inspect" in run(T.inspect_pixels(blank))
    assert run(T.inspect_pixels(path, output_path="/proc/nope/pic.png")).startswith("Failed to inspect pixels")


def test_output_path_follows_the_picture_rules_of_the_sibling_tools(tmp_path):
    path = _png("guard", _sprite(True))
    before = open(path, "rb").read()
    assert "input file" in run(T.inspect_pixels(path, output_path=path))
    assert "input file" in run(T.inspect_pixels(path, output_path=path[:-4]))          # '.png' is added, so this is the same file
    other = _png("guard2", _sprite(False))
    assert "input file" in run(T.inspect_pixels(other, reference=path, output_path=path))   # the reference is protected too
    assert open(path, "rb").read() == before
    assert "traversal" in run(T.inspect_pixels(path, output_path="../../x/pic.png"))
    res = json.loads(run(T.inspect_pixels(path, output_path=str(tmp_path / "inspect"))))
    assert res["picture"] == str(tmp_path / "inspect.png") and Image.open(res["picture"]).width > 30


def test_region_may_arrive_as_a_list_through_the_server():
    from aseprite_mcp import mcp
    path = _png("lst", _sprite(True))
    text = run(mcp.call_tool("inspect_pixels", {"filename": path, "region": [0, 0, 20, 20]}))[0].text
    assert json.loads(text)["findings"][0]["pixels"] == [[15, 10]]
