"""Dataset builder: crop sampler, shard format, source labelling (synthetic images in tmp dirs)."""
import json

import numpy as np
from PIL import Image

from training import degrade as D
from training import make_dataset as M


def _png(path, size=(48, 56), transparent=True):
    a = np.zeros((*size, 4), np.uint8)
    a[..., 3] = 255
    a[..., :3] = (200, 160, 120)
    if transparent:
        a[:, :4] = 0
    a[10:size[0] - 10, 10:size[1] - 10, :3] = (40, 30, 50)
    a[12:size[0] - 12, 12:size[1] - 12, :3] = (220, 90, 90)
    Image.fromarray(a).save(path)


def test_random_crop_stays_inside_and_has_enough_art():
    rng = np.random.default_rng(0)
    img = np.zeros((50, 70, 4), np.uint8)
    img[10:40, 20:60] = 255
    for _ in range(30):
        y, x, s = M.random_crop(rng, img, lo=16, hi=64)
        assert s <= 50 and 0 <= y <= 50 - s and 0 <= x <= 70 - s
        assert (img[y:y + s, x:x + s, 3] > 0).mean() >= 0.25


def test_random_crop_gives_up_on_an_empty_image():
    assert M.random_crop(np.random.default_rng(0), np.zeros((40, 40, 4), np.uint8)) is None


def test_random_crop_prefers_crops_with_lines():
    rng = np.random.default_rng(0)
    img = np.zeros((64, 128, 4), np.uint8)
    img[..., 3] = 255
    line = np.zeros((64, 128), bool)
    line[:, 100:] = True  # lines only on the right
    for _ in range(10):
        y, x, s = M.random_crop(rng, img, lo=32, hi=32, line=line)
        assert line[y:y + s, x:x + s].any()


def test_sources_label_user_files_without_their_names(tmp_path):
    pj, user = tmp_path / "pj", tmp_path / "user"
    (pj / "clean").mkdir(parents=True)
    user.mkdir()
    for i in (7, 8):
        _png(pj / "clean" / f"{i}.png")
    _png(user / "secret_name.png")
    json.dump([{"id": 7, "split": "train"}, {"id": 8, "split": "test"}], open(pj / "index.json", "w"))
    paths, labels = M.sources(str(pj), str(user), "train")
    assert [p.endswith("7.png") for p in paths] == [True] and labels == ["7"]
    paths, labels = M.sources(str(pj), str(user), "test")
    assert labels == ["8", "user/0"] and paths[1].endswith("secret_name.png")


def test_build_writes_padded_shards_and_meta(tmp_path):
    paths = []
    for i, size in enumerate(((48, 56), (40, 40))):
        _png(tmp_path / f"{i}.png", size)
        paths.append(str(tmp_path / f"{i}.png"))
    meta = M.build("train", paths, ["a", "b"], 6, str(tmp_path / "out"), 0, 2, 16, 32, (0.01, 0.05))
    assert meta["pairs"] == 6 and meta["sources"] == ["a", "b"]
    z = np.load(tmp_path / "out" / "train" / "shard_0000.npz")
    assert z["clean"].shape == (6, 32, 32, 4) and z["defect"].shape == (6, 32, 32)
    assert z["src"].max() < 2
    for i, (h, w) in enumerate(z["hw"]):
        assert 16 <= h == w <= 32
        for k in ("clean", "dirty", "changed", "defect", "line"):
            assert not z[k][i, h:].any() and not z[k][i, :, w:].any()  # zero padding
        assert ((z["defect"][i] > 0) == z["changed"][i]).all()
        assert ((z["clean"][i] != z["dirty"][i]).any(-1) == z["changed"][i]).all()
        assert z["changed"][i].any()
