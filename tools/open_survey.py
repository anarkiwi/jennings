"""Why :func:`jennings.memo.flow` leaves a tune open: which cells keep each state from repeating.

``run GATE OUT`` takes the tunes a :mod:`flow_survey` gate left open, ``named OUT PATHS`` given
PSIDs; per tune, the fed cells' repeat (relearned until they settle) and the cells outside them
that differ there, or each fed cell's own period and the kept cells' repeat. ``tally OUT`` sums.
"""

import argparse
import collections
import json
import math
import multiprocessing
import multiprocessing.pool
import os
import pathlib
import resource
import sys
import time

import numpy as np
from tqdm import tqdm

import flow_survey

#: The calls :func:`jennings.memo.flow` learns from first.
LEARN = 1 << 18
#: The calls run at a time when stepping a machine.
STEP = 1 << 16
#: I/O, volatile to play.
VOLATILE = (range(0xD000, 0xE000),)
#: The most cells described per tune.
DESCRIBED = 64


def location(loc):
    """``loc`` as :func:`jennings.coverage.components.location` names it."""
    from jennings.coverage import components  # pylint: disable=import-outside-toplevel

    return components.location(int(loc))


def kind(loc, col, reg):
    """What the values ``col`` of location ``loc`` at each entry look like (``reg`` the
    first register location)."""
    if loc >= reg:
        return "flag" if loc - reg >= 8 else "register"
    if 0x100 <= loc < 0x200:
        return "stack"
    d = np.diff(col.astype(np.int16)) % 256
    moved = d != 0
    if not moved.any():
        return "constant"
    if np.unique(d[moved]).size == 1:
        return "counter" if moved.all() else "clocked counter"
    a, b = col[:-1][moved].astype(np.int16), col[1:][moved].astype(np.int16)
    shifted = (b == (a << 1) & 255) | (b == ((a << 1) | 1) & 255)
    shifted |= (b == a >> 1) | (b == (a >> 1) | 128)
    return "shift register" if shifted.mean() > 0.9 else "value"


def period(col):
    """The least period of the uint8 sequence ``col`` over its second half, None where it has
    none within a quarter of its length."""
    data = np.ascontiguousarray(col[len(col) // 2 :]).tobytes()
    n, key, at = len(data), data[:64], 1
    while 0 < at <= n // 2:
        at = data.find(key, at)
        if at < 0 or at > n // 2:
            return None
        if data[at:] == data[: n - at]:
            return at
        at += 1
    return None


def describe(locs, rows, comps, reg):
    """A record per location of ``locs`` (columns of ``rows``): its period over the rows, kind,
    distinct values, the sites it taints, and how many locations it depends on."""
    taints = collections.defaultdict(set)
    for (pc, what), cells in comps.sites.items():
        for c in cells:
            taints[c].add((what, pc))
    persistent = set(comps.persistent)
    out = []
    for i, loc in enumerate(locs):
        per = period(rows[:, i])
        sites = sorted(taints.get(loc, ()))
        out.append(
            {
                "cell": location(loc),
                "period": per,
                "kind": kind(loc, rows[:, i], reg),
                "values": int(np.unique(rows[:, i]).size),
                "sites": dict(collections.Counter(w for w, _ in sites)),
                "site_pcs": ["%s$%04X" % (w, pc) for w, pc in sites[:6]],
                "deps": sorted(location(d) for d in comps.deps.get(loc, ()))[:8],
                "persistent": loc in persistent,
                "fed": loc in comps.feed,
            }
        )
    return out


def step(m, play, calls, cells=()):
    """``m`` run ``calls`` calls of ``play`` on; uint8 rows of ``cells`` at each entry."""
    rows, done = [], 0
    while done < calls:
        n = min(STEP, calls - done)
        stop, got = m.trajectory(play, 0, flow_survey.MAX_CYCLES, n, list(cells))
        if stop != "sp":
            raise RuntimeError("a call ended at %r" % stop)
        rows.append(np.asarray(got, np.uint8).reshape(n, len(cells)))
        done += n
    return np.concatenate(rows) if rows else np.zeros((0, len(cells)), np.uint8)


def entry_state(m, whole, reg):
    """The values of the whole-state locations ``whole`` at ``m``'s next entry."""
    ram = np.frombuffer(bytes(m.memory), np.uint8)
    regs = {1: m.x, 2: m.y}
    flags = {8: 0x01, 9: 0x02, 10: 0x04, 11: 0x08, 13: 0x40, 14: 0x80}
    out = []
    for c in whole:
        if c < reg:
            out.append(int(ram[c]))
        elif c - reg in regs:
            out.append(regs[c - reg])
        else:
            out.append(int(bool(m.p & flags[c - reg])))
    return np.asarray(out, np.uint8)


def first_tail(state, play, cells, calls):
    """The first entry whose ``cells`` equal those at entry ``calls``, by a weighted hash of
    each entry's cells checked byte for byte."""
    from jennings.coverage import components as C  # pylint: disable=import-outside-toplevel

    w = np.random.default_rng(0).integers(1, 1 << 62, len(cells), dtype=np.uint64)
    m, hashes = C.machine(state), []
    for lo in range(0, calls + 1, STEP):
        rows = step(m, play, min(STEP, calls + 1 - lo), cells)
        hashes.append((rows.astype(np.uint64) * w).sum(axis=1))
    hashes = np.concatenate(hashes)
    for t in np.flatnonzero(hashes[:calls] == hashes[calls]).tolist():
        m = C.machine(state)
        a = step(m, play, t + 1, cells)[-1]
        b = step(m, play, calls - t, cells)[-1]
        if (a == b).all():
            return t
    return None


def fed_repeat(state, play, limit):
    """``(comps, end, at, learned)``: the fed cells learned over ``learned`` calls, at least
    :data:`LEARN` and at least the ``at`` calls to the memo's first repeat of them."""
    # pylint: disable=import-outside-toplevel
    from jennings import memo
    from jennings.coverage import components as C

    kw = {"acc": 0, "max_cycles": flow_survey.MAX_CYCLES, "exclude": VOLATILE}
    learned = LEARN
    comps = C.learn(state, play, learned, **kw)
    while True:
        got = memo.orbit(
            C.machine(state),
            play,
            0,
            flow_survey.MAX_CYCLES,
            limit,
            cells=sorted(comps.feed),
            volatile=VOLATILE,
        )
        end, at = got[0], int(got[1])
        if end != "closed" or at <= learned:
            return comps, end, at, learned
        learned = at
        comps = C.learn(state, play, learned, **kw)


def needless(state, play, comps, at, window):
    """The record of the fed cells' repeat at entry ``at``: its first entry and the cells of
    the whole state that differ between the two."""
    # pylint: disable=import-outside-toplevel
    from jennings import memo
    from jennings.coverage import components as C
    from jennings.devices.mpu6502 import REG

    tail = first_tail(state, play, sorted(comps.feed), at)
    rec = {"fed_tail": tail, "fed_period": None if tail is None else at - tail}
    if tail is None:
        return rec
    whole = memo.state_cells(**flow_survey.RAM)
    m = C.machine(state)
    step(m, play, tail)
    a = entry_state(m, whole, REG)
    step(m, play, at - tail)
    differ = [c for c, x, y in zip(whole, a, entry_state(m, whole, REG)) if x != y]
    rows = step(C.machine(state), play, window, differ[:DESCRIBED])
    rec.update(needless_n=len(differ))
    rec["needless_cells"] = describe(differ[:DESCRIBED], rows, comps, REG)
    return rec


def fed_open(state, play, comps, limit, window):
    """The record of fed cells that do not repeat: those without a period of their own over
    ``window`` calls (:func:`period`), the periods' least common multiple, and the kept cells'
    repeat."""
    # pylint: disable=import-outside-toplevel
    from jennings import kept, memo
    from jennings.coverage import components as C
    from jennings.devices.mpu6502 import REG

    feed = sorted(comps.feed)
    cells = describe(feed, step(C.machine(state), play, window, feed), comps, REG)
    rec = {"open_cells": [c for c in cells if c["period"] is None]}
    rec["fed_lcm"] = math.lcm(*(c["period"] for c in cells if c["period"]))
    keep, units, depth = kept.units(comps)
    rec.update(kept=len(keep), units=[len(u.cells) for u in units], depth=depth)
    if keep:
        got = memo.orbit(
            C.machine(state), play, 0, flow_survey.MAX_CYCLES, limit, cells=keep, volatile=VOLATILE
        )
        rec.update(kept_end=got[0], kept_at=int(got[1]))
        if got[0] == "closed" and got[1] <= comps.calls:
            rec["followed"] = followed(state, play, comps, keep, units)
    return rec


def followed(state, play, comps, keep, units):
    """Per unit of ``units``, ``(repeated, runs, steps)`` of following it through the kept
    cycle of ``keep`` on the calls ``comps`` was learned from, as :func:`jennings.kept.native`
    does; ``"runs"`` where their situations run reach :data:`jennings.kept.RUNS`."""
    # pylint: disable=import-outside-toplevel
    from jennings import kept, memo
    from jennings.coverage import components as C

    feed = sorted(comps.feed)
    rows = C.trajectory(state, play, feed, comps.calls, max_cycles=flow_survey.MAX_CYCLES)
    cells = keep + [c for u in units for c in u.cells]
    order = {c: i for i, c in enumerate(feed)}
    rows = np.ascontiguousarray(rows[:, [order[c] for c in cells]])
    rep = memo._first_repeat(rows[:, : len(keep)])  # pylint: disable=protected-access
    col = {c: i for i, c in enumerate(cells)}
    spec = [([col[c] for c in u.cells], [col[c] for c in u.context]) for u in units]
    m = C.machine(state)
    regs = m.a, m.x, m.y, m.sp, m.p
    got = kept._core().follow_units(  # pylint: disable=protected-access
        bytes(m.memory),
        regs,
        play,
        0,
        flow_survey.MAX_CYCLES,
        cells,
        rows.tobytes(),
        len(keep),
        rep[0],
        rep[1] - rep[0],
        spec,
        [(r.start, r.stop) for r in VOLATILE],
        kept.CHAIN,
        kept.RUNS,
    )
    out = [[bool(g[0]), int(g[1]), int(g[2])] for g in got]
    return {
        "units": out,
        "runs": sum(g[1] for g in out) >= kept.RUNS,
        "tail": rep[0],
        "period": rep[1] - rep[0],
    }


def diagnose(state, play, limit, window):
    """The record of one state: the fed cells' repeat and the cells that keep the whole state
    from repeating there, or, where the fed cells do not repeat, why."""
    start = time.time()
    comps, end, at, learned = fed_repeat(state, play, limit)
    rec = {"play": play, "persistent": len(comps.persistent), "fed": len(comps.feed)}
    rec.update(learned=learned, fed_end=end, fed_at=at)
    rec["fed_cells"] = [location(c) for c in sorted(comps.feed)]
    if end == "closed":
        rec.update(needless(state, play, comps, at, window))
    else:
        rec.update(fed_open(state, play, comps, limit, window))
    rec["seconds"] = round(time.time() - start, 2)
    return rec


def run(conn, job):
    """A contained :func:`diagnose` of ``job`` (path, limit, window, GiB, states spec as
    :func:`flow_survey.states_of` takes it), sent on ``conn``."""
    path, limit, window, memory, spec = job
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (memory << 30, memory << 30))
    play, states = flow_survey.states_of(spec, pathlib.Path(path).read_bytes())
    try:
        rec = diagnose(states[0], play, limit, window)
    except RuntimeError as e:
        rec = {"error": str(e)}
    conn.send({"stage": "done", **rec})


def contained(job, wall, ctx):
    """The record of ``job``, killed past ``wall`` seconds."""
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=run, args=(send, job), daemon=True)
    start = time.time()
    proc.start()
    send.close()
    rec = {"stage": "start"}
    while rec["stage"] != "done":
        if time.time() > start + wall:
            rec["why"] = "wall"
            break
        try:
            if recv.poll(2):
                rec = recv.recv()
        except (EOFError, OSError):
            rec["why"] = "died"
            break
    proc.kill()
    proc.join()
    rec["wall"] = round(time.time() - start, 2)
    return rec


def picked(rec, which):
    """Whether the gate record ``rec`` is one ``which`` picks: ``open`` (the flow open),
    ``fallback`` (the flow's fallback taken), ``reference`` (the reference open)."""
    got = rec["got"]
    if which == "open":
        return got.get("end") == "open"
    if which == "fallback":
        return got.get("route") == "fallback"
    return rec["ref"].get("end") == "open"


def gate_paths(gate, which):
    """The paths of the gate JSON lines ``gate`` that ``which`` picks (:func:`picked`)."""
    rows = (json.loads(line) for line in gate.read_text().splitlines())
    return [r["path"] for r in rows if picked(r, which)]


def survey(paths, opts):
    """Diagnose ``paths`` into ``opts.out``, resuming it."""
    done = set()
    if opts.out.exists():
        done = {json.loads(line)["path"] for line in opts.out.read_text().splitlines()}
    todo = [p for p in paths if str(p) not in done]
    print(f"{len(paths)} tunes, {len(todo)} to run", flush=True)
    ctx = multiprocessing.get_context("forkserver")

    def one(path):
        return path, contained(
            (str(path), opts.limit, opts.window, opts.memory, opts.states), opts.wall, ctx
        )

    with (
        multiprocessing.pool.ThreadPool(opts.jobs) as pool,
        open(opts.out, "a", encoding="utf-8") as f,
    ):
        recs = pool.imap_unordered(one, todo)
        for path, rec in tqdm(recs, total=len(todo), mininterval=10):
            f.write(json.dumps({"path": str(path), **rec}) + "\n")
            f.flush()


def verdict(rec):
    """The class of a record: ``needless`` (the fed cells repeat), ``fed open`` (they do not),
    or why it has none."""
    if rec.get("why") or rec.get("error"):
        return rec.get("why") or "error"
    return "needless" if rec.get("fed_end") == "closed" else "fed " + rec.get("fed_end", "?")


def tally(rows):
    """Lines of text summing the classes of ``rows`` and the kinds of their cells."""
    out = [f"{len(rows)} tunes"]
    for v, n in collections.Counter(verdict(r) for r in rows).most_common():
        out.append(f"  {n:5d}  {v}")
    kinds = collections.Counter()
    for r in rows:
        kinds.update((c["kind"], "fed") for c in r.get("open_cells", ()))
        kinds.update((c["kind"], "needless") for c in r.get("needless_cells", ()))
    out.append("cells: " + ", ".join(f"{k} {w} {n}" for (k, w), n in kinds.most_common()))
    return out


def main(argv=None):
    """Command line entry."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    limits = argparse.ArgumentParser(add_help=False)
    limits.add_argument("--limit", type=int, default=4_000_000)
    limits.add_argument("--window", type=int, default=1 << 20)
    limits.add_argument("--wall", type=float, default=1200)
    limits.add_argument("--memory", type=int, default=12)
    limits.add_argument("--jobs", type=int, default=16)
    limits.add_argument("--states", default="liftcheck:song_states")
    r = sub.add_parser("run", parents=[limits])
    r.add_argument("gate", type=pathlib.Path)
    r.add_argument("out", type=pathlib.Path)
    r.add_argument("--which", default="open", choices=("open", "fallback", "reference"))
    n = sub.add_parser("named", parents=[limits])
    n.add_argument("out", type=pathlib.Path)
    n.add_argument("paths", type=pathlib.Path, nargs="+")
    t = sub.add_parser("tally")
    t.add_argument("out", type=pathlib.Path)
    opts = p.parse_args(argv)
    if opts.command == "run":
        survey(gate_paths(opts.gate, opts.which), opts)
    elif opts.command == "named":
        survey(opts.paths, opts)
    else:
        rows = [json.loads(line) for line in opts.out.read_text().splitlines()]
        print("\n".join(tally(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
