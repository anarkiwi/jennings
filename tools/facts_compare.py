"""Compare jennings.coverage.facts.certify with a reference copy of its module, per input.

    python tools/facts_compare.py REF.py INPUT.pkl... [--jobs N] [--side both|new|ref]

Each input pickles one call's ``{"states", "pc", "volatile", "values", "kwargs"}``.
"""

import argparse
import dataclasses
import importlib.util
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from jennings.coverage import facts as F

#: The threads each worker's numerical libraries may use.
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS")


def reference(path):
    """The facts module at `path`, loaded beside the installed one."""
    spec = importlib.util.spec_from_file_location("jennings.coverage._facts_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timed(mod, doc):
    """``(facts or the refusal's text, seconds)`` of `mod`'s ``certify`` on input `doc`."""
    t = time.perf_counter()
    try:
        got = mod.certify(doc["states"], doc["pc"], doc["volatile"], doc["values"], **doc["kwargs"])
    except mod.Unproven as e:
        got = f"{type(e).__name__}: {e}"
    return got, time.perf_counter() - t


def same(a, b):
    """Whether facts or refusals `a` and `b`, of two copies of the module, are equal."""
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    names = [f.name for f in dataclasses.fields(a)]
    return names == [f.name for f in dataclasses.fields(b)] and all(
        getattr(a, n) == getattr(b, n) for n in names
    )


def compare(ref, path, side="both"):
    """The record of input `path`: its seconds per side run and, with both, whether the facts
    are equal."""
    doc = pickle.loads(Path(path).read_bytes())
    rec = {"input": str(path), "states": len(doc["states"]), "values": bool(doc["values"])}
    got = {}
    for name, mod in (("new", F), ("ref", reference(ref) if side != "new" else None)):
        if side in (name, "both"):
            got[name], rec[f"{name}_s"] = timed(mod, doc)
    if side == "both":
        rec["equal"] = same(got["new"], got["ref"])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref", help="the reference facts.py")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--side", choices=("both", "new", "ref"), default="both")
    args = ap.parse_args(argv)
    for name in THREADS:
        os.environ.setdefault(name, "2")
    bad = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        todo = [pool.submit(compare, args.ref, p, args.side) for p in args.inputs]
        for fut in tqdm(as_completed(todo), total=len(todo), desc="inputs", unit="input"):
            rec = fut.result()
            bad += rec.get("equal") is False
            print(json.dumps(rec), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
