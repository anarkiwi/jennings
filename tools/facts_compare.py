"""Compare jennings.coverage.facts.certify with a reference copy of its module, per input.

    python tools/facts_compare.py REF.py INPUT.pkl... [--also REF2.py]... [--jobs N] [--side S]
        [--dump DIR] [--against DIR] [--timeout S] [--whole] [--memo-limit N]

Each input pickles one call's ``{"states", "pc", "volatile", "values", "kwargs"}``; each
state's certificate is found once and given to every side, so they differ only after it.
``--dump`` saves the new side's facts per input and ``--against`` compares them with facts
another build saved, so two installs (certificates included) are compared whole; ``--whole``
times the new side's ``certify`` with its own certificates, none found beforehand;
``--memo-limit 0`` takes every state by the certificate route.
"""

import argparse
import dataclasses
import importlib.util
import json
import os
import pickle
import signal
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


def differing(a, b):
    """The fields in which facts or refusals `a` and `b` differ (``["refusal"]`` where either
    is a refusal and they are unequal)."""
    if isinstance(a, str) or isinstance(b, str):
        return [] if a == b else ["refusal"]
    names = [f.name for f in dataclasses.fields(a)]
    if names != [f.name for f in dataclasses.fields(b)]:
        return ["fields"]
    return [n for n in names if getattr(a, n) != getattr(b, n)]


def same(a, b):
    """Whether facts or refusals `a` and `b`, of two copies of the module, are equal."""
    return not differing(a, b)


def saved(path, folder):
    """The file in `folder` holding input `path`'s facts."""
    path = Path(path)
    return Path(folder) / f"{path.parent.name}-{path.stem}.pkl"


class Expired(Exception):
    """An input that ran past its time."""


def _expire(*_):
    raise Expired


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def compare(
    ref, path, side="both", also=(), dump=None, against=None, timeout=None, whole=False, memo=None
):
    """The record of input `path`: its seconds per side run and, with both, whether the facts
    are equal; each of `also`, references beside `ref`, as ``also_<stem>_s`` and
    ``also_<stem>_equal``; ``against_equal`` and ``against_differ`` its new facts against those
    saved in `against`, after saving them in `dump`. Past `timeout` seconds, ``expired``. With
    `whole`, the new side alone, its certificates its own; `memo` the ``memo_limit`` if given."""
    rec = {"input": str(path)}
    if timeout:
        signal.signal(signal.SIGALRM, _expire)
        signal.alarm(int(timeout))
    try:
        _compare(rec, ref, path, side, also, dump, against, whole, memo)
    except Expired:
        rec["expired"] = timeout
    finally:
        if timeout:
            signal.alarm(0)
    return rec


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _compare(rec, ref, path, side, also, dump, against, whole=False, memo=None):
    """Fill `rec` as :func:`compare` describes."""
    doc = pickle.loads(Path(path).read_bytes())
    if memo is not None:
        doc["kwargs"] = {**doc["kwargs"], "memo_limit": memo}
    rec.update(states=len(doc["states"]), values=bool(doc["values"]))
    if whole:
        side, also, t = "new", (), time.perf_counter()
        try:
            got = {
                "new": F.certify(
                    doc["states"], doc["pc"], doc["volatile"], doc["values"], **doc["kwargs"]
                )
            }
        except F.Unproven as e:
            got = {"new": f"{type(e).__name__}: {e}"}
        rec["new_s"] = time.perf_counter() - t
        _saved(rec, path, got, dump, against)
        return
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
    _saved(rec, path, got, dump, against)


def _saved(rec, path, got, dump, against):
    """Save `got`'s new facts of input `path` in `dump` and compare them with those in
    `against`, into `rec`."""
    if "new" in got and dump:
        Path(dump).mkdir(parents=True, exist_ok=True)
        saved(path, dump).write_bytes(pickle.dumps(got["new"]))
    if "new" in got and against:
        rec["against_differ"] = differing(
            got["new"], pickle.loads(saved(path, against).read_bytes())
        )
        rec["against_equal"] = not rec["against_differ"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref", help="the reference facts.py")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--also", action="append", default=[], help="another reference facts.py")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--side", choices=("both", "new", "ref"), default="both")
    ap.add_argument("--dump", help="a folder to save each input's new facts in")
    ap.add_argument("--against", help="a folder of facts saved by --dump to compare with")
    ap.add_argument("--timeout", type=float, help="seconds an input may take")
    ap.add_argument("--whole", action="store_true", help="time certify with its own certificates")
    ap.add_argument("--memo-limit", type=int, help="the memo_limit every input is certified with")
    args = ap.parse_args(argv)
    for name in THREADS:
        os.environ.setdefault(name, "2")
    bad = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        more = (args.dump, args.against, args.timeout, args.whole, args.memo_limit)
        todo = [pool.submit(compare, args.ref, p, args.side, args.also, *more) for p in args.inputs]
        for fut in tqdm(as_completed(todo), total=len(todo), desc="inputs", unit="input"):
            rec = fut.result()
            bad += any(v is False for k, v in rec.items() if k.endswith("equal"))
            bad += "expired" in rec
            print(json.dumps(rec), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
