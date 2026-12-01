"""Compare jennings.coverage.facts.certify with a reference copy of its module, per input.

    python tools/facts_compare.py REF.py INPUT.pkl... [--also REF2.py]... [--jobs N] [--side S]

Each input pickles one call's ``{"states", "pc", "volatile", "values", "kwargs"}``; each
state's certificate is found once and given to every side, so they differ only after it.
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


def certificates(doc):
    """``{state: (certificate, verdict) or the refusal}`` of each of input `doc`'s states."""
    run = {k: doc["kwargs"][k] for k in ("limit", "max_cycles", "inputs") if k in doc["kwargs"]}
    out = {}
    for state in map(bytes, doc["states"]):
        if state not in out:
            try:
                out[state] = F.certificate(state, doc["pc"], doc["volatile"], F.TAINT, **run)
            except F.Unproven as e:
                out[state] = e
    return out


def given(mod, certs):
    """A ``certificate`` for `mod` answering from `certs`, a refusal as `mod`'s own."""

    def certificate(image, *_, **__):
        got = certs[bytes(image)]
        if isinstance(got, F.Unproven):
            kind = mod.Dependent if isinstance(got, F.Dependent) else mod.Unproven
            refusal = kind.__new__(kind)
            Exception.__init__(refusal, str(got))
            refusal.sites = getattr(got, "sites", ())
            raise refusal
        return got

    return certificate


def timed(mod, doc, certs):
    """``(facts or the refusal's text, seconds)`` of `mod`'s ``certify`` on input `doc`, its
    certificates those of `certs`."""
    own, mod.certificate = mod.certificate, given(mod, certs)
    t = time.perf_counter()
    try:
        got = mod.certify(doc["states"], doc["pc"], doc["volatile"], doc["values"], **doc["kwargs"])
    except mod.Unproven as e:
        got = f"{type(e).__name__}: {e}"
    finally:
        mod.certificate = own
    return got, time.perf_counter() - t


def same(a, b):
    """Whether facts or refusals `a` and `b`, of two copies of the module, are equal."""
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    names = [f.name for f in dataclasses.fields(a)]
    return names == [f.name for f in dataclasses.fields(b)] and all(
        getattr(a, n) == getattr(b, n) for n in names
    )


def compare(ref, path, side="both", also=()):
    """The record of input `path`: its seconds per side run and, with both, whether the facts
    are equal; each of `also`, references beside `ref`, as ``also_<stem>_s`` and
    ``also_<stem>_equal``."""
    doc = pickle.loads(Path(path).read_bytes())
    rec = {"input": str(path), "states": len(doc["states"]), "values": bool(doc["values"])}
    t = time.perf_counter()
    certs = certificates(doc)
    rec["certificate_s"] = time.perf_counter() - t
    got = {}
    for name, mod in (("new", F), ("ref", reference(ref) if side != "new" else None)):
        if side in (name, "both"):
            got[name], rec[f"{name}_s"] = timed(mod, doc, certs)
    if side == "both":
        rec["equal"] = same(got["new"], got["ref"])
        for path_ in also:
            name = f"also_{Path(path_).stem}"
            other, rec[f"{name}_s"] = timed(reference(path_), doc, certs)
            rec[f"{name}_equal"] = same(got["new"], other)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref", help="the reference facts.py")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--also", action="append", default=[], help="another reference facts.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--side", choices=("both", "new", "ref"), default="both")
    args = ap.parse_args(argv)
    for name in THREADS:
        os.environ.setdefault(name, "2")
    bad = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        todo = [pool.submit(compare, args.ref, p, args.side, args.also) for p in args.inputs]
        for fut in tqdm(as_completed(todo), total=len(todo), desc="inputs", unit="input"):
            rec = fut.result()
            bad += any(v is False for k, v in rec.items() if k.endswith("equal"))
            print(json.dumps(rec), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
