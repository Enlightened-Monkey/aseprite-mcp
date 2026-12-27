#!/usr/bin/env python3
"""Run every test file once, spread over N parallel pytest processes.

usage: python scripts/run_tests.py [N]      (default: half the CPUs, at most 4)

Files are balanced by their durations from the last run (.test_durations.json, gitignored), by file size the
first time. Exit code 0 only when every part passed and every test file found was run.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".test_durations.json"


def split(files: list[str], weights: dict[str, float], parts: int) -> list[list[str]]:
    """Heaviest first, each into the lightest part so far; empty parts are dropped."""
    bins = [[0.0, []] for _ in range(parts)]
    for f in sorted(files, key=lambda f: (-weights[f], f)):
        lightest = min(bins, key=lambda b: b[0])
        lightest[0] += weights[f]
        lightest[1].append(f)
    return [names for _, names in bins if names]


def weights_for(files: list[str], cached: dict) -> dict[str, float]:
    """Seconds from the last run; a file not timed yet counts by its size, on the same scale."""
    size = {f: (ROOT / f).stat().st_size for f in files}
    known = [f for f in files if f in cached]
    per_byte = sum(cached[f] for f in known) / sum(size[f] for f in known) if known else 1.0
    return {f: cached[f] if f in cached else size[f] * per_byte for f in files}


def main() -> int:
    parts = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, min(4, (os.cpu_count() or 2) // 2))
    files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("test_*.py"))
    try:
        cached = json.loads(CACHE.read_text())
    except (OSError, ValueError):
        cached = {}
    env = {k: v for k, v in os.environ.items() if k != "ASE_PYTEST_BASE"}   # one shared folder would break the parts
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    started, failed, taken, ran = time.time(), False, {}, []
    with tempfile.TemporaryDirectory(prefix="run-tests-") as tmp:
        jobs = []
        for i, names in enumerate(split(files, weights_for(files, cached), max(1, parts))):
            log = open(f"{tmp}/p{i}.log", "w+")
            cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={tmp}/b{i}",
                   "--durations=0", "--durations-min=0", "-rfE", *names]
            jobs.append((i, names, log, time.time(), subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=log)))
        for i, names, log, start, job in jobs:
            code = job.wait()
            log.seek(0)
            text = log.read()
            log.close()
            lines = text.strip().splitlines()
            print(f"part {i} ({len(names)} files): {lines[-1].strip('= ') if lines else 'no output'} [exit {code}]")
            for line in lines:
                if line.startswith(("FAILED", "ERROR")):
                    print("  " + line)
            if code and not any(line.startswith(("FAILED", "ERROR")) for line in lines):
                print("\n".join("  " + line for line in lines[-20:]))
            failed |= bool(code)
            for seconds, path in re.findall(r"^([\d.]+)s (?:setup|call|teardown) +(\S+?)::", text, re.M):
                taken[path] = taken.get(path, 0.0) + float(seconds)
            ran += [f for f in names if f in taken]
    missing = sorted(set(files) - set(ran))
    if missing:
        print(f"NOT RUN: {', '.join(missing)}")
    CACHE.write_text(json.dumps({**cached, **{f: round(taken[f], 2) for f in ran}}, indent=1))
    print(f"{len(ran)} of {len(files)} test files run in {time.time() - started:.0f} s: "
          + ("FAILED" if failed or missing else "passed"))
    return 1 if failed or missing else 0


if __name__ == "__main__":
    sys.exit(main())
