"""Check :func:`jennings.memo.flow` against :func:`jennings.memo.orbit` on HVSC tunes.

``run HVSC INDEX OUT``: a seeded sample of ``INDEX``'s PSIDs with a play address (``--only``
those listed), each first song's post-init state (``--states``: ``MODULE:FUNCTION`` giving
``(play, states)``) through both engines in contained processes, on the devices of a machine
where ``--machine`` (``MODULE:FUNCTION`` of the PSID bytes and play) gives one; ``tally OUT``
sums the verdicts and ``compare A B`` sets two runs' flows side by side.
"""

import argparse
import collections
import hashlib
import importlib
import json
import multiprocessing
import os
import pathlib
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

#: All RAM but the I/O area, which is volatile.
RAM = {"keep": [range(0xD000), range(0xE000, 0x10000)], "volatile": [range(0xD000, 0xE000)]}
#: The CPU cycles one call may take.
MAX_CYCLES = 2_000_000
#: The verdict of a run whose result equals the reference's.
SAME = "same"


def function_of(spec):
    """The function ``spec``, ``MODULE:FUNCTION``, names."""
    module, function = spec.split(":")
    return getattr(importlib.import_module(module), function)


def states_of(spec, psid):
    """``(play, states)`` of the PSID bytes ``psid`` by ``spec``, ``MODULE:FUNCTION``."""
    return function_of(spec)(psid)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def engine_run(engine, mpu, play, limit, machine=None):
    """``(end, states, accesses, edges, stats)`` of ``engine`` ("flow" or "memo") on ``mpu``,
    ``machine``'s devices answering their addresses where one is given."""
    from jennings import memo  # pylint: disable=import-outside-toplevel

    more = {} if machine is None else {"machine": machine}
    if engine == "flow":
        return memo.flow(mpu, play, 0, MAX_CYCLES, limit, **RAM, **more)
    held, keep = RAM["volatile"], RAM["keep"]
    if machine is not None:
        held = machine.volatile(held)
        keep = [*keep, *(range(lo, hi) for lo, hi in machine.answered())]
    cells = {"cells": memo.state_cells(keep, held)}
    return memo.orbit(mpu, play, 0, MAX_CYCLES, limit, volatile=RAM["volatile"], **cells, **more)


def machine_of(spec, path, play):
    """The machine ``spec`` (``MODULE:FUNCTION`` of the PSID bytes and play) gives the PSID at
    ``path``, or None without a spec."""
    return function_of(spec)(pathlib.Path(path).read_bytes(), play) if spec else None


def prelude(path, memory, spec):
    """``(play, states)`` of the PSID at ``path`` by ``spec``, in a contained process held to
    ``memory`` GiB, with no core dumps and stderr discarded."""
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (memory << 30, memory << 30))
    return states_of(spec, pathlib.Path(path).read_bytes())


def run(conn, job):
    """A contained run of ``job`` (path, engine, limit, GiB, states spec, machine spec), sent
    on ``conn``."""
    path, engine, limit, memory, spec, *rest = job
    from jennings.coverage import components  # pylint: disable=import-outside-toplevel

    play, states = prelude(path, memory, spec)
    machine = machine_of(rest[0] if rest else None, path, play)
    conn.send({"stage": "state", "play": play, "songs": len(states)})
    start = time.time()
    mpu = components.machine(states[0])
    end, calls, acc, edges, stats = engine_run(engine, mpu, play, limit, machine)
    conn.send(
        {
            "stage": "done",
            "end": end,
            "calls": int(calls),
            "seconds": round(time.time() - start, 3),
            "accesses": np.asarray(acc, dtype=np.uint64).tolist(),
            "edges": np.asarray(edges, dtype=np.uint64).tolist(),
            "digest": digest(acc, edges),
            "route": stats.get("route"),
            "stats": {k: int(v) for k, v in stats.items() if isinstance(v, (int, np.integer))},
        }
    )


def digest(accesses, edges):
    """A hex digest of the sorted distinct ``accesses`` and ``edges``."""
    h = hashlib.sha256()
    for keys in (accesses, edges):
        h.update(np.unique(np.asarray(keys, dtype=np.uint64)).tobytes() + b"|")
    return h.hexdigest()


def contained(job, wall, ctx, target=None):
    """The last record of ``job`` run by ``target`` (default :func:`run`), killed past ``wall``
    seconds; a child that ends its run is left to exit, holding no lock it shares when killed."""
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=target or run, args=(send, job), daemon=True)
    start = time.time()
    proc.start()
    send.close()
    rec, why = {"stage": "start"}, None
    while rec["stage"] != "done":
        left = start + wall - time.time()
        if left <= 0:
            proc.kill()
            why = "wall"
            break
        try:
            if recv.poll(min(left, 2)):
                rec = recv.recv()
        except (EOFError, OSError):
            why = "died"
            break
    proc.join()
    rec["why"], rec["exit"], rec["wall"] = why, proc.exitcode, round(time.time() - start, 2)
    return rec


def compare(ref, got):
    """``(verdict, counts)`` of the run ``got`` against the reference run ``ref``."""
    out = {}
    for name in ("accesses", "edges"):
        want, have = set(ref.get(name, ())), set(got.get(name, ()))
        out[name] = {"ref": len(want), "got": len(have)}
        out[name].update(missing=len(want - have), extra=len(have - want))
        out[name]["missing_first"] = sorted(want - have)[:8]
        out[name]["extra_first"] = sorted(have - want)[:8]
    if got["stage"] != "done":
        return "did not finish", out
    if ref["stage"] != "done":
        return "reference did not finish", out
    missing = out["accesses"]["missing"] + out["edges"]["missing"]
    extra = out["accesses"]["extra"] + out["edges"]["extra"]
    if ref["end"] != "closed":
        if missing:
            return "WRONG: misses what the open reference found", out
        return "reference open", out
    if got["end"] != ref["end"]:
        return "WRONG: ends otherwise", out
    if missing:
        return "WRONG: misses what the reference found", out
    return ("WRONG: has what the reference lacks" if extra else SAME), out


def tune(path, opts, ctx):
    """The record of one tune: both engines' runs and the comparison."""
    job = lambda engine: (
        str(path),
        engine,
        opts.limit,
        opts.memory,
        opts.states,
        getattr(opts, "machine", None),
    )
    ref, got = contained(job("memo"), opts.wall, ctx), contained(job("flow"), opts.wall, ctx)
    verdict, sets = compare(ref, got)
    slim = lambda r: {k: v for k, v in r.items() if k not in ("accesses", "edges")}
    return {"path": str(path), "verdict": verdict, "sets": sets, "ref": slim(ref), "got": slim(got)}


def sample(index, n, seed):
    """``n`` paths of the PSIDs with a play address in the JSON lines ``index``, by ``seed``."""
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    pool = sorted(r["path"] for r in rows if r.get("format") == "PSID" and r.get("play"))
    picked = np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False)
    return [pool[i] for i in sorted(picked.tolist())]


def survey(opts, work=None):
    """Run the sample into ``opts.out``, resuming it: a record per path by ``work(path, opts,
    ctx)``, :func:`tune` by default."""
    paths = sample(opts.index, opts.n, opts.seed)
    if opts.only:
        only = {line.strip() for line in opts.only.read_text().splitlines() if line.strip()}
        paths = [q for q in paths if q in only or str(opts.hvsc / q) in only]
    done = set()
    if opts.out.exists():
        done = {json.loads(line)["path"] for line in opts.out.read_text().splitlines()}
    todo = [q for q in paths if str(opts.hvsc / q) not in done]
    print(f"{len(paths)} sampled, {len(todo)} to run", flush=True)
    ctx = multiprocessing.get_context("forkserver")
    with ThreadPoolExecutor(opts.jobs) as ex, open(opts.out, "a", encoding="utf-8") as f:
        futures = [ex.submit(work or tune, opts.hvsc / q, opts, ctx) for q in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), mininterval=30):
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()


def named(opts):
    """Run the tunes ``opts.paths`` into ``opts.out``, one line each to stdout."""
    ctx = multiprocessing.get_context("forkserver")
    with open(opts.out, "a", encoding="utf-8") as f:
        for path in tqdm(opts.paths):
            row = tune(path, opts, ctx)
            f.write(json.dumps(row) + "\n")
            f.flush()
            got, ref = row["got"], row["ref"]
            print(path.name, row["verdict"], got.get("route"), got.get("stats"), flush=True)
            print(f"  seconds {got.get('seconds')} memo {ref.get('seconds')}", flush=True)


def references(mpu, play, limit):
    """``{name: (end, calls, accesses, edges)}`` of the memo over RAM alone and over the whole
    state, and of :func:`jennings.memo.flow`, each from a copy of ``mpu``."""
    from jennings import memo  # pylint: disable=import-outside-toplevel
    from jennings.coverage import components  # pylint: disable=import-outside-toplevel

    from jennings.devices.mpu6502 import REG  # pylint: disable=import-outside-toplevel

    ram = [c for c in memo.state_cells(**RAM) if c < REG]
    runs = {
        "memo over RAM": lambda m: memo.orbit(
            m, play, 0, MAX_CYCLES, limit, cells=ram, volatile=RAM["volatile"]
        ),
        "memo over the whole state": lambda m: engine_run("memo", m, play, limit),
        "flow": lambda m: engine_run("flow", m, play, limit),
    }
    out = {}
    for name, go in tqdm(runs.items(), desc="references"):
        end, calls, acc, edges, _stats = go(components.machine(mpu))
        out[name] = (
            end,
            int(calls),
            set(np.asarray(acc).tolist()),
            set(np.asarray(edges).tolist()),
        )
    return out


def reference(opts):
    """Print each reference of one state and how its sets differ from the others'."""
    from jennings.coverage import components  # pylint: disable=import-outside-toplevel

    if opts.play is not None:
        mpu, play = components.machine(opts.path.read_bytes()), int(opts.play, 16)
    else:
        play, states = states_of(opts.states, opts.path.read_bytes())
        mpu = components.machine(states[0])
    got = references(mpu, play, opts.limit)
    for name, (end, calls, acc, edges) in got.items():
        print(f"{name}: {end} at {calls} calls, {len(acc)} accesses, {len(edges)} edges")
    names = list(got)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for k, what in ((2, "accesses"), (3, "edges")):
                only_a, only_b = sorted(got[a][k] - got[b][k]), sorted(got[b][k] - got[a][k])
                print(f"  {what} only in {a}: {len(only_a)} {[hex(x) for x in only_a[:8]]}")
                print(f"  {what} only in {b}: {len(only_b)} {[hex(x) for x in only_b[:8]]}")


def tally(rows):
    """Lines of text: the verdicts, the routes, the seconds and every wrong tune of ``rows``."""
    out = [f"{len(rows)} tunes"]
    for verdict, n in collections.Counter(r["verdict"] for r in rows).most_common():
        out.append(f"  {n:5d}  {verdict}")
    ends = collections.Counter((r["ref"].get("end"), r["verdict"]) for r in rows)
    out.append(
        "by the reference's end: "
        + ", ".join(f"{e}/{v} {n}" for (e, v), n in sorted(ends.items(), key=str))
    )
    routes = collections.Counter(r["got"].get("route") for r in rows)
    out.append("routes: " + ", ".join(f"{k} {v}" for k, v in routes.most_common()))
    same = [r for r in rows if r["verdict"] == SAME]
    ref = sum(r["ref"].get("seconds", 0) for r in same)
    got = sum(r["got"].get("seconds", 0) for r in same)
    slower = sum(r["got"]["seconds"] > r["ref"]["seconds"] for r in same)
    out.append(f"seconds on the same: memo {ref:.1f}, flow {got:.1f}; slower on {slower}")
    for r in rows:
        if r["verdict"].startswith("WRONG"):
            s = r["sets"]
            out.append(
                f"{r['verdict']}: {r['path']} route {r['got'].get('route')} accesses "
                f"{s['accesses']['missing']} missing {s['accesses']['extra']} extra, edges "
                f"{s['edges']['missing']} missing {s['edges']['extra']} extra"
            )
    return out


def compare_runs(a, b):
    """Lines of text: how the flows of runs ``a`` and ``b`` (rows by path) differ in verdict,
    end, route, counted stats and sets, and their seconds on the paths both ran."""
    rows_a, rows_b = ({r["path"]: r for r in rows} for rows in (a, b))
    both = sorted(set(rows_a) & set(rows_b))
    keys = ("end", "calls", "route", "stats", "digest")
    out, differ = [f"{len(both)} paths in both"], 0
    for path in both:
        ra, rb = rows_a[path], rows_b[path]
        if ra["got"].get("stage") != "done" or rb["got"].get("stage") != "done":
            out.append(f"unfinished: {path} {ra['got'].get('why')} {rb['got'].get('why')}")
            continue
        stats = lambda r: {k: v for k, v in r["got"].get("stats", {}).items() if k != "seconds"}
        diff = [k for k in keys if k != "stats" and ra["got"].get(k) != rb["got"].get(k)]
        diff += ["stats"] if stats(ra) != stats(rb) else []
        diff += ["verdict"] if ra["verdict"] != rb["verdict"] else []
        if diff:
            differ += 1
            out.append(f"differs in {', '.join(diff)}: {path}")
    done = [p for p in both if "seconds" in rows_a[p]["got"] and "seconds" in rows_b[p]["got"]]
    by = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for p in done:
        route = rows_a[p]["got"].get("route")
        by[route][0] += 1
        by[route][1] += rows_a[p]["got"]["seconds"]
        by[route][2] += rows_b[p]["got"]["seconds"]
    for route, (n, sa, sb) in sorted(by.items(), key=str):
        out.append(f"route {route}: {n} tunes, {sa:.1f} s against {sb:.1f} s")
    out.append(f"{differ} differ")
    return out


def limits_parser(wall):
    """The options of a contained run: its call limit, ``wall`` seconds, GiB and states spec."""
    limits = argparse.ArgumentParser(add_help=False)
    limits.add_argument("--limit", type=int, default=4_000_000)
    limits.add_argument("--wall", type=float, default=wall)
    limits.add_argument("--memory", type=int, default=12)
    limits.add_argument("--states", default="liftcheck:song_states")
    limits.add_argument("--machine", help="MODULE:FUNCTION giving a jennings.machine.Machine")
    return limits


def load(path):
    """The records of the JSON lines file ``path``."""
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines()]


def sample_args(parser):
    """``parser`` given the arguments of a run over a sample of HVSC."""
    parser.add_argument("hvsc", type=pathlib.Path)
    parser.add_argument("index", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--only", type=pathlib.Path, help="a file of the sampled paths to run")
    return parser


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def sampled(doc, wall, work, summed, argv=None, more=None):
    """The command line of a tool of ``doc`` over a sample: ``run`` gives each path's record by
    ``work`` (as :func:`survey` takes it; the options of :func:`limits_parser` of ``wall`` and
    those ``more(parser)`` adds), ``tally`` prints the lines ``summed(records)`` gives."""
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    run_args = sample_args(sub.add_parser("run", parents=[limits_parser(wall)]))
    if more is not None:
        more(run_args)
    t = sub.add_parser("tally")
    t.add_argument("out", type=pathlib.Path)
    opts = p.parse_args(argv)
    if opts.command == "run":
        survey(opts, work)
    else:
        print("\n".join(summed(load(opts.out))))
    return 0


def main(argv=None):
    """Command line entry."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    limits = limits_parser(300)
    sample_args(sub.add_parser("run", parents=[limits]))
    o = sub.add_parser("named", parents=[limits])
    o.add_argument("out", type=pathlib.Path)
    o.add_argument("paths", type=pathlib.Path, nargs="+")
    f = sub.add_parser("reference", parents=[limits])
    f.add_argument("path", type=pathlib.Path, help="a PSID, or 64 KiB of RAM with --play")
    f.add_argument("--play", help="hex play address of a RAM image")
    t = sub.add_parser("tally")
    t.add_argument("out", type=pathlib.Path)
    c = sub.add_parser("compare")
    c.add_argument("a", type=pathlib.Path)
    c.add_argument("b", type=pathlib.Path)
    opts = p.parse_args(argv)
    if opts.command == "run":
        survey(opts)
    elif opts.command == "named":
        named(opts)
    elif opts.command == "reference":
        reference(opts)
    elif opts.command == "compare":
        print("\n".join(compare_runs(load(opts.a), load(opts.b))))
    else:
        print("\n".join(tally(load(opts.out))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
