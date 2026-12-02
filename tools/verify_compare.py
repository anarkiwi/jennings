"""Verify each state's certificate of saved facts inputs with every taint, and compare.

    python tools/verify_compare.py INPUT.pkl... [--taints calls classes]

Each input is as ``tools/facts_compare.py`` takes it; one JSON record per distinct state.
"""

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path

from tqdm import tqdm

from jennings.coverage import certificate as V
from jennings.coverage import facts as F

#: The threads each run's numerical libraries may use.
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS")


def verdicts(path, taints=V.TAINTS):
    """Per distinct state of input `path`: its certificate's verdict under each of `taints`,
    their seconds, and whether all are equal; a refused certificate's text instead."""
    doc = pickle.loads(Path(path).read_bytes())
    kw = doc["kwargs"]
    limit, inputs = kw.get("limit", F.LIMIT), kw.get("inputs", F.IO)
    out = []
    for n, state in enumerate(dict.fromkeys(F._flat(s) for s in doc["states"])):
        rec = {"input": str(path), "state": n}
        try:
            cert = V.certify(
                state,
                doc["pc"],
                limit,
                max_cycles=kw.get("max_cycles", F.MAX_CYCLES),
                exclude=F.exclude(doc["volatile"]),
                inputs=inputs,
            )
        except RuntimeError as e:
            rec["refused"] = str(e)
            out.append(rec)
            continue
        if isinstance(cert, V.Open):
            rec["refused"] = "open"
            out.append(rec)
            continue
        got = {}
        for taint in taints:
            t = time.perf_counter()
            got[taint] = dataclasses.asdict(V.verify(state, cert, taint=taint))
            rec[f"{taint}_s"] = time.perf_counter() - t
        rec["calls"], rec["ok"] = int(cert.calls), got[taints[0]]["ok"]
        rec["equal"] = all(v == got[taints[0]] for v in got.values())
        out.append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--taints", nargs="+", default=list(V.TAINTS), choices=V.TAINTS)
    args = ap.parse_args(argv)
    for name in THREADS:
        os.environ.setdefault(name, "2")
    bad = 0
    for path in tqdm(args.inputs, desc="inputs", unit="input"):
        for rec in verdicts(path, tuple(args.taints)):
            bad += rec.get("equal") is False
            print(json.dumps(rec), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
