"""One lock per sprite file across server processes, held for a whole tool call.

Every tool reads the file, computes and saves it again: two processes doing that at once lose
one edit while both report success. The lock is a flock on a small file in a per-user temp
folder, named after the real path of the sprite. Where fcntl is missing (Windows) there is no lock.
"""
import asyncio
import contextlib
import contextvars
import hashlib
import os
import tempfile
import time

try:
    import fcntl
except ImportError:     # shortcut: no lock on Windows; upgrade to msvcrt.locking when two servers share a file there
    fcntl = None

WAIT_SECONDS = 60
_held: contextvars.ContextVar[frozenset] = contextvars.ContextVar("held_sprite_locks", default=frozenset())


def _lock_path(path: str) -> str:
    folder = os.path.join(tempfile.gettempdir(), f"aseprite-mcp-locks-{os.getuid()}")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    return os.path.join(folder, hashlib.sha1(path.encode()).hexdigest() + ".lock")


@contextlib.asynccontextmanager
async def sprite_locks(paths, wait: float | None = None):
    """Hold the lock of every file in `paths` (sorted, so two callers cannot deadlock each other).

    A lock this task already holds is not taken again (a tool that calls a tool). Raises
    TimeoutError naming the file when it stays locked for `wait` seconds.
    """
    wait = WAIT_SECONDS if wait is None else wait
    keys = sorted({os.path.realpath(p) for p in paths})
    if fcntl is None or not keys:
        yield
        return
    fds = []
    try:
        for key in keys:
            if key in _held.get():
                continue
            fd = os.open(_lock_path(key), os.O_CREAT | os.O_RDWR, 0o600)
            fds.append(fd)
            deadline = asyncio.get_running_loop().time() + wait
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if asyncio.get_running_loop().time() > deadline:
                        raise TimeoutError(f"{key} is in use by another aseprite-mcp process (waited {wait:g} s); try again")
                    await asyncio.sleep(0.05)
        token = _held.set(_held.get() | set(keys))
        try:
            yield
        finally:
            _held.reset(token)
    finally:
        for fd in fds:
            os.close(fd)    # closing releases the flock


@contextlib.contextmanager
def held(paths, wait: float | None = None):
    """sprite_locks for code that is not async: takes, without yielding to other tasks, what is not held yet."""
    wait = WAIT_SECONDS if wait is None else wait
    fds = []
    try:
        for key in sorted({os.path.realpath(p) for p in paths} - _held.get()) if fcntl else ():
            fds.append(os.open(_lock_path(key), os.O_CREAT | os.O_RDWR, 0o600))
            deadline = time.monotonic() + wait
            while True:
                try:
                    fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{key} is in use by another aseprite-mcp process (waited {wait:g} s); try again")
                    time.sleep(0.05)
        yield
    finally:
        for fd in fds:
            os.close(fd)
