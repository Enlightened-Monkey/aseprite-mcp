"""Locked layers stay as they are, whatever a tool or script does.

Aseprite refuses edits to a locked layer in its window, but scripts and most of the API do not. So a run
that reaches a file with a locked layer (core/commands.py) works on a temporary copy next to it, hidden
".<name>.mcp-stage-*". The copy replaces the original only when the content of each locked layer (or layer
in a locked group) is still there, on a layer that is still locked, and nobody else saved the original in
between; otherwise the copy is thrown away. The original is never written before that, so a killed run
leaves it as it was. Renaming, reordering and regrouping are fine: layers are matched by content.

Files with no locked layer cost one look at their first frame and are written directly. Limits: a script
(run_lua_script) that builds the path of a file at run time, without it being a tool argument or a literal
in the script, is not seen; a script of a staged file sees the copy's name in spr.filename.
"""
import contextlib
import contextvars
import hashlib
import os
import re
import struct
import tempfile
import zlib

from .filelock import held

_ASE = (".aseprite", ".ase")

# Tools whose job changes the whole canvas or whole frames, and what a locked layer must still keep.
# Every other tool (and every direct call) gets "edit": the frames that existed keep their locked pixels,
# in order; added frames may only repeat pixels the layer already had.
JOBS = {
    "build_loop": "loop",          # re-arranges whole frames: repeats, reorders, drops
    "delete_frame": "delete",      # removes one frame and what is on it
    "crop_canvas": "shift",        # moves every cel by the crop origin; a locked background is cut at the border
    "set_color_mode": "colour",    # converts colours; silhouettes and positions stay
}


class _Stage:
    """A file with a locked layer as a call found it, and the copy the call works on."""

    def __init__(self, real: str, shown: str):
        with open(real, "rb") as f:
            self.data = f.read()
        self.real, self.shown = real, shown
        self.mode = os.stat(real).st_mode & 0o7777
        self.digest = self.checked = hashlib.sha1(self.data).digest()
        self.error = ""          # why the copy may not replace the original
        try:
            self.path = self._copy(os.path.dirname(real))
        except OSError as e:     # read-only folder, full disk: reading still works, from the temp folder
            self.error = f"no temporary copy can be made next to it ({e.strerror})"
            self.path = self._copy(tempfile.gettempdir())

    def _copy(self, folder: str) -> str:
        stem, ext = os.path.splitext(os.path.basename(self.real))
        fd, path = tempfile.mkstemp(prefix=f".{stem.encode()[:80].decode(errors='ignore')}.mcp-stage-", suffix=ext, dir=folder)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.data)
            os.chmod(path, self.mode)
        except OSError:
            os.remove(path)
            raise
        return path

    def now(self) -> bytes | None:
        try:
            with open(self.path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None

    def shows(self, text: str) -> str:
        """A message about the copy, told about the original."""
        return text.replace(self.path, self.shown).replace(os.path.basename(self.path), os.path.basename(self.real))


class _Call:
    def __init__(self, tool: str = "", args: dict | None = None):
        self.tool, self.args = tool, args or {}
        self.stages: dict[str, _Stage] = {}   # real path -> stage
        self.violation = ""                   # why nothing of this call may be kept
        self.unlock = False


_call: contextvars.ContextVar["_Call | None"] = contextvars.ContextVar("lockguard_call", default=None)
_unlocking: contextvars.ContextVar[bool] = contextvars.ContextVar("lockguard_unlocking", default=False)


@contextlib.contextmanager
def unlocking():
    """The runs inside are meant to unlock a layer (set_layer locked=false): its pixels stay, the flag may go."""
    token = _unlocking.set(True)
    try:
        yield
    finally:
        _unlocking.reset(token)


# ------------------------------------------------------------ reading .aseprite files

def _chunks(data: bytes, at: int):
    """(type, start, end) of the chunks of the frame at `at`."""
    _, magic, old, _, new = struct.unpack_from("<IHHH2xI", data, at)
    if magic != 0xF1FA:
        raise ValueError("bad frame header")
    pos = at + 16
    for _ in range(new or old):
        size, kind = struct.unpack_from("<IH", data, pos)
        if size < 6 or pos + size > len(data):
            raise ValueError("bad chunk")
        yield kind, pos + 6, pos + size
        pos += size


def _layer(data: bytes, pos: int, header_flags: int) -> dict:
    flags, kind, level, _, _, blend, opacity = struct.unpack_from("<6HB", data, pos)
    name_len, = struct.unpack_from("<H", data, pos + 16)
    name = data[pos + 18:pos + 18 + name_len].decode("utf-8", "replace")
    valid = header_flags & (2 if kind == 1 else 1)
    return {"name": name, "group": kind == 1, "tilemap": struct.unpack_from("<I", data, pos + 18 + name_len)[0] if kind == 2 else None,
            "level": level, "visible": bool(flags & 1), "editable": bool(flags & 2), "background": bool(flags & 8),
            "blend": blend if valid else 0, "opacity": opacity if valid else 255}


def has_locked(path: str) -> bool:
    """True when the .aseprite file holds a locked layer, or cannot be read far enough to tell.
    Reads only the first frame's chunk headers."""
    try:
        with open(path, "rb") as f:
            head = f.read(144)
            if len(head) < 6 or struct.unpack_from("<H", head, 4)[0] != 0xA5E0:
                return False
            size, = struct.unpack_from("<I", head, 128)
            data = head[128:] + f.read(max(0, size - 16))
        return any(kind == 0x2004 and not struct.unpack_from("<H", data, start)[0] & 2 for kind, start, _ in _chunks(data, 0))
    except (FileNotFoundError, IsADirectoryError):
        return False
    except Exception:       # unreadable is not the same as unlocked
        return True


def groups_of(data: bytes) -> list[tuple[tuple, tuple]]:
    """(names from the top, (opacity, blend mode, visible)) of every group. Aseprite's script API does not
    report a group's opacity or blend mode."""
    header_flags, = struct.unpack_from("<I", data, 14)
    stack, out = [], []
    for kind, pos, _ in _chunks(data, 128):
        if kind == 0x2004:
            layer = _layer(data, pos, header_flags)
            del stack[layer["level"]:]
            if layer["group"]:
                stack.append(layer["name"])
                out.append((tuple(stack), (layer["opacity"], layer["blend"], layer["visible"])))
    return out


def layers_of(data: bytes, window: tuple | None = None) -> tuple[list[dict], int]:
    """(pixel layers bottom to top, number of frames) of an .aseprite file.

    Each layer: {"path", "locked" (itself or a group above it), "opacity" (with the groups'), "cels":
    {frame number: (x, y, cel opacity, width, height, digest of the RGBA, digest of the silhouette)}}, the
    cels trimmed to their visible pixels, so a re-saved or re-cut cel with the same picture is equal. Only
    digests are kept, one cel is unpacked at a time. window (x0, y0, x1, y1) cuts the background layer."""
    import numpy as np
    magic, frames, depth, header_flags = struct.unpack_from("<4xHH4xHI", data, 0)
    if magic != 0xA5E0:
        raise ValueError("not an Aseprite file")
    transparent = data[28]
    layers, raw, tilesets = [], {}, {}
    palette = np.zeros((256, 4), np.uint8)
    new_palette = False
    at = 128
    for frame in range(1, frames + 1):
        for kind, pos, end in _chunks(data, at):
            if kind == 0x2004:
                layers.append(_layer(data, pos, header_flags))
            elif kind == 0x2019:
                new_palette = True
                _, first, last = struct.unpack_from("<III", data, pos)
                pos += 20
                for i in range(first, last + 1):
                    entry_flags, *rgba = struct.unpack_from("<H4B", data, pos)
                    pos += 6
                    if entry_flags & 1:
                        pos += 2 + struct.unpack_from("<H", data, pos)[0]
                    if i < 256:
                        palette[i] = rgba
            elif kind == 0x0004 and not new_palette:
                packets, = struct.unpack_from("<H", data, pos)
                pos, i = pos + 2, 0
                for _ in range(packets):
                    i += data[pos]
                    count = data[pos + 1] or 256
                    pos += 2
                    for _ in range(count):
                        palette[i % 256] = (*data[pos:pos + 3], 255)
                        i, pos = i + 1, pos + 3
            elif kind == 0x2023:
                number, flags, count, tw, th = struct.unpack_from("<IIIHH", data, pos)
                pos += 32
                pos += 2 + struct.unpack_from("<H", data, pos)[0]
                if flags & 1:
                    pos += 8
                if flags & 2:
                    size, = struct.unpack_from("<I", data, pos)
                    tilesets[number] = (tw, th, count, zlib.decompress(data[pos + 4:pos + 4 + size]))
            elif kind == 0x2005:
                index, x, y, opacity, how = struct.unpack_from("<HhhBH", data, pos)
                raw[index, frame] = (x, y, opacity, how, pos + 16, end)
        at += struct.unpack_from("<I", data, at)[0]

    def rgba(buf, w, h, background):
        a = np.frombuffer(buf, np.uint8)
        if depth == 32:
            out = a.reshape(h, w, 4).copy()
        elif depth == 16:
            out = a.reshape(h, w, 2)[..., [0, 0, 0, 1]].copy()
        else:
            index = a.reshape(h, w)
            out = palette[index]
            if background:
                out[..., 3] = 255
            else:
                out[index == transparent] = 0
        out[out[..., 3] == 0] = 0
        return out

    def picture(index, frame):
        x, y, opacity, how, pos, end = raw[index, frame]
        layer = layers[index]
        w, h = struct.unpack_from("<HH", data, pos)
        if how == 0:
            return x, y, opacity, rgba(data[pos + 4:end], w, h, layer["background"])
        if how == 2:
            return x, y, opacity, rgba(zlib.decompress(data[pos + 4:end]), w, h, layer["background"])
        bits, id_mask, flip_x, flip_y, flip_d = struct.unpack_from("<HIIII", data, pos + 4)
        tiles = np.frombuffer(zlib.decompress(data[pos + 32:end]), {8: "<u1", 16: "<u2", 32: "<u4"}[bits]).reshape(h, w)
        tileset = tilesets.get(layer["tilemap"])
        if tileset is None:   # an external tileset: compare the tile numbers themselves
            return x, y, opacity, np.ascontiguousarray(tiles.astype("<u4")[..., None].view(np.uint8))
        tw, th, count, buf = tileset
        sheet = rgba(buf, tw, th * count, False)
        out = np.zeros((h * th, w * tw, 4), np.uint8)
        for (row, col), value in np.ndenumerate(tiles):
            number = int(value) & id_mask
            if 0 < number < count:
                tile = sheet[number * th:(number + 1) * th]
                if value & flip_d and tw == th:
                    tile = tile.swapaxes(0, 1)
                if value & flip_x:
                    tile = tile[:, ::-1]
                if value & flip_y:
                    tile = tile[::-1]
                out[row * th:(row + 1) * th, col * tw:(col + 1) * tw] = tile
        return x, y, opacity, out

    stack, out = [], []   # stack: the groups above the current layer
    for index, layer in enumerate(layers):
        del stack[layer["level"]:]
        above = stack[-1] if stack else {"path": "", "locked": False, "opacity": 1.0}
        node = {"path": above["path"] + layer["name"], "locked": above["locked"] or not layer["editable"],
                "opacity": above["opacity"] * layer["opacity"] / 255}
        if layer["group"]:
            stack.append({**node, "path": node["path"] + "/"})
            continue
        node["background"] = layer["background"]
        cels = node["cels"] = {}
        done = {}   # frame -> its entry, None for an empty picture

        def entry(frame, seen=()):
            if frame not in done:
                x, y, opacity, how, pos, _ = raw[index, frame]
                if how == 1:     # a linked cel shares the picture, position and opacity of another frame's
                    other = struct.unpack_from("<H", data, pos)[0] + 1
                    if (index, other) not in raw or other in seen:
                        raise ValueError("broken linked cel")
                    done[frame] = entry(other, (*seen, frame))
                else:
                    x, y, opacity, img = picture(index, frame)
                    if window and layer["background"]:
                        x0, y0 = max(0, window[0] - x), max(0, window[1] - y)
                        img = img[y0:max(y0, window[3] - y), x0:max(x0, window[2] - x)]
                        x, y = x + x0, y + y0
                    ys, xs = np.nonzero(img.any(-1))
                    done[frame] = None
                    if len(xs):
                        part = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                        done[frame] = (x + int(xs.min()), y + int(ys.min()), opacity, part.shape[1], part.shape[0],
                                       hashlib.sha1(part.tobytes()).digest(), hashlib.sha1((part[..., -1] > 0).tobytes()).digest())
            return done[frame]

        for frame in range(1, frames + 1):
            if (index, frame) in raw and entry(frame):
                cels[frame] = done[frame]
        out.append(node)
    return out, frames


# ------------------------------------------------------------ comparing

def _same(job: str, a: dict, b: dict, before_frames: int, after_frames: int, shift: tuple) -> bool:
    """Does layer b (after) still hold what layer a (before) held, as far as the job allows?"""
    if a["opacity"] != b["opacity"]:
        return False
    old = [a["cels"].get(f) for f in range(1, before_frames + 1)]
    new = [b["cels"].get(f) for f in range(1, after_frames + 1)]
    if job == "loop":
        return set(new) <= set(old)
    if job == "delete":
        return after_frames == before_frames - 1 and any(new == old[:i] + old[i + 1:] for i in range(before_frames))
    if job == "shift":
        dx, dy = shift
        return new == [c and (c[0] - dx, c[1] - dy, *c[2:]) for c in old]
    if job == "colour":
        return [c and (*c[:5], c[6]) for c in old] == [c and (*c[:5], c[6]) for c in new]
    had, i = set(old) | {None}, 0     # edit: the old frames in order, anything between them a repeat
    for c in new:
        if i < before_frames and c == old[i]:
            i += 1
        elif c not in had:
            return False
    return i == before_frames


def broken(before: bytes, after: bytes, job: str = "edit", args: dict | None = None, unlock: bool = False) -> list[str]:
    """Paths of the locked layers of `before` that `after` no longer holds on a locked layer."""
    window_old = window_new = None
    shift = (0, 0)
    if job == "shift":   # the background is cut to the canvas: compare what both canvases cover
        args = args or {}
        dx, dy = shift = int(args.get("x", 0)), int(args.get("y", 0))
        (w0, h0), (w1, h1) = struct.unpack_from("<HH", before, 8), struct.unpack_from("<HH", after, 8)
        window_old, window_new = (dx, dy, dx + w1, dy + h1), (-dx, -dy, w0 - dx, h0 - dy)
    old, old_frames = layers_of(before, window_old)
    new, new_frames = layers_of(after, window_new)
    lost = []
    for layer in old:
        if not layer["locked"]:
            continue

        def holds(candidate):
            return (candidate["locked"] or unlock) and _same(job, layer, candidate, old_frames, new_frames, shift)

        # as many layers must hold this content as did before: a twin left behind does not stand in for it
        twins = sum(1 for l in old if l["locked"] and l["opacity"] == layer["opacity"] and l["cels"] == layer["cels"])
        if sum(1 for l in new if holds(l)) < twins:
            lost.append(layer["path"])
    return lost


# ------------------------------------------------------------ around a run

_LITERAL = re.compile(r'"((?:\\.|[^"\\\n])*\.(?:aseprite|ase))"|\'((?:\\.|[^\'\\\n])*\.(?:aseprite|ase))\''
                      r'|\[\[([^\n\]]*\.(?:aseprite|ase))\]\]', re.I)


_OUTPUTS = ("--save-as", "--sheet", "--data")


def _literal(groups) -> str:
    """The text of a Lua string literal matched by _LITERAL."""
    text = next(g for g in groups if g)
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "r": "\r", "0": "\0"}.get(m[1], m[1]), text)


def reachable(args: list[str]) -> list[str]:
    """Sprite files a run can write: with a script, those on the command line and those named in it; without
    one Aseprite only writes its outputs (an input that is not one keeps its own name in exports)."""
    if "--script" not in args[:-1]:
        return [a for flag, a in zip(args, args[1:]) if flag in _OUTPUTS and a.lower().endswith(_ASE)]
    with open(args[args.index("--script") + 1], encoding="utf-8", errors="replace") as f:
        named = [_literal(groups) for groups in _LITERAL.findall(f.read())]
    return [p for p in [a for a in args if a.lower().endswith(_ASE)] + named if "\0" not in p]


def _stage(call: _Call, paths) -> dict[str, _Stage]:
    """Stage every file among `paths` that has a locked layer; returns the stages for those paths."""
    mine = {}
    for path in paths:
        real = os.path.realpath(path)
        if real not in call.stages and os.path.isfile(real) and has_locked(real):
            call.stages[real] = _Stage(real, path)
        if real in call.stages:
            mine[real] = call.stages[real]
    return mine


def _redirect(args: list[str], stages: dict) -> tuple[list[str], str]:
    """The command line and script of a run, pointed at the copies; also the temporary script to remove."""
    from .commands import lua_escape
    if not stages:
        return args, ""

    def copy_of(path):
        stage = stages.get(os.path.realpath(path)) if "\0" not in path else None
        return stage.path if stage else None

    scripted = "--script" in args[:-1]
    new = [copy_of(a) or a if a.lower().endswith(_ASE) and (scripted or args[i - 1] in _OUTPUTS) else a
           for i, a in enumerate(args)]
    if not scripted:
        return new, ""
    at = args.index("--script") + 1
    with open(args[at], encoding="utf-8", errors="surrogateescape") as f:
        text = f.read()

    def point(match):
        path = copy_of(_literal(match.groups()))
        return f'"{lua_escape(path)}"' if path else match[0]

    pointed = _LITERAL.sub(point, text)
    if pointed == text:
        return new, ""
    with tempfile.NamedTemporaryFile(suffix=".lua", delete=False, mode="w", encoding="utf-8", errors="surrogateescape") as f:
        f.write(pointed)
    new[at] = f.name
    return new, f.name


def _check(call: _Call, stage: _Stage) -> str:
    """The reason the copy may not replace the original, or "". Anything that stops the check refuses."""
    data = stage.now()
    name = os.path.basename(stage.real)
    if data is not None and hashlib.sha1(data).digest() == stage.checked:
        return ""
    try:
        if data is None:
            lost = [l["path"] for l in layers_of(stage.data)[0] if l["locked"]]   # the file was deleted or moved
        else:
            lost = broken(stage.data, data, JOBS.get(call.tool, "edit"), call.args, call.unlock)
            stage.checked = hashlib.sha1(data).digest()
    except Exception as e:     # MemoryError too: unchecked is refused
        return (f"the locked layers of {name} cannot be checked ({type(e).__name__}: {e}), so nothing was written. "
                "Open and save the file in Aseprite, or unlock its layers there.")
    if not lost:
        return ""
    names = ", ".join(f"'{n}'" for n in dict.fromkeys(lost))
    return locked_message(lost[0], stage.shown, call.tool, names)


def _commit(call: _Call) -> str:
    """Replace each original whose copy changed, unless somebody else saved it since the call read it."""
    changed = []
    for stage in call.stages.values():
        data = stage.now()
        if data is not None and hashlib.sha1(data).digest() != stage.digest:
            if why := _check(call, stage):     # a run that ended in an exception was never checked
                return why
            if stage.error:
                return f"cannot write {stage.shown}: {stage.error}; nothing was written."
            changed.append(stage)
    try:
        with held([s.real for s in changed]):
            for stage in changed:
                try:
                    with open(stage.real, "rb") as f:
                        same = hashlib.sha1(f.read()).digest() == stage.digest
                except FileNotFoundError:
                    same = False
                if not same:
                    return (f"{os.path.basename(stage.real)} was saved by another program while {call.tool or 'this call'} "
                            "was working; nothing was written, run it again.")
            for stage in changed:
                os.chmod(stage.path, stage.mode)
                with open(stage.path, "rb") as f:
                    os.fsync(f.fileno())
                os.replace(stage.path, stage.real)
    except (OSError, TimeoutError) as e:
        return f"cannot write {', '.join(s.shown for s in changed)}: {e}"
    return ""


def _discard(call: _Call) -> None:
    for stage in call.stages.values():
        with contextlib.suppress(FileNotFoundError):
            os.remove(stage.path)
    call.stages.clear()


def locked_message(layer: str, path: str, tool: str = "", names: str = "") -> str:
    return (f"layer {names or repr(layer)} is locked: {tool or 'this call'} would change, move or delete its pixels, "
            f"so {os.path.basename(path)} was left as it was before this call. Work on another layer, or unlock it "
            f"first with set_layer(filename, layer_name=\"{layer}\", locked=false) (a locked group is unlocked "
            "by the group's name).")


class _Run:
    """One Aseprite run: `args` to start it with, then `done` with what it printed."""

    def __init__(self, call: _Call, args: list[str], own: bool):
        self.call, self.own, self.args, self.stages, self.script, self.refusal = call, own, args, {}, "", ""

    def shown(self, text: str) -> str:
        for stage in self.stages.values():
            text = stage.shows(text or "")
        return text or ""

    def done(self, output: str = "", killed: int = 0) -> tuple[str, str]:
        """(why the run failed or "", output about the original paths). A call of its own commits here."""
        if self.stages and killed:
            self.call.violation = self.call.violation or f"Aseprite was stopped by signal {killed}; nothing was written."
        for stage in self.stages.values():
            self.call.violation = self.call.violation or _check(self.call, stage)
        if self.own and not self.call.violation:
            self.call.violation = _commit(self.call)
        return self.call.violation if self.stages else "", self.shown(output)


@contextlib.contextmanager
def around_run(args: list[str]):
    """Around one Aseprite run. Yields a _Run; its `refusal` is set when the run must not start."""
    call = _call.get()
    run = _Run(call or _Call(), args, call is None)
    run.call.unlock = run.call.unlock or _unlocking.get()
    script = ""
    try:
        try:
            run.stages = _stage(run.call, reachable(args))
            run.args, script = _redirect(args, run.stages)
        except OSError as e:
            run.refusal = f"cannot make a temporary copy, so nothing was written: {e}"
        yield run
    finally:
        if script:
            os.remove(script)
        if run.own:
            _discard(run.call)


@contextlib.contextmanager
def around_call(tool: str, arguments: dict):
    """Around one tool call: all its scripts work on one copy per locked file, which replaces the original
    once, at the end, so there is no half state. After the block, `violation` holds the refusal. A tool that
    raises leaves the originals as they were."""
    call = _Call(tool, arguments)
    token = _call.set(call)
    try:
        yield call
        if not call.violation:
            call.violation = _commit(call)
    finally:
        _call.reset(token)
        _discard(call)
