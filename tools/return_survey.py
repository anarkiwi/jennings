"""Survey how the calls of HVSC tunes' play routines end.

``run HVSC INDEX OUT``: the sample :mod:`flow_survey` takes, each song's post-init state called
``--calls`` times, every call's end classed by :func:`kind`; ``tally OUT`` sums the kinds and
lists the tunes whose calls end other than by the RTS of their own frame.
"""

import collections
import sys

import flow_survey
from jennings.devices.mpu6502 import HOME

#: The opcodes that return from a subroutine or interrupt.
RTS, RTI = 0x60, 0x40
#: A call that ended by the RTS of its own frame.
OWN = "rts"
#: The kinds of call that did not return, each ending the calls of its state.
STAYS = ("cycles", "jam")
#: The bytes kept of where a call that returned otherwise would go on.
AHEAD = 12


def kind(mpu, start, last):
    """How the call ``mpu`` just ran ended, ``start`` its SP before the call and ``last`` the
    PC of its last instruction: :data:`OWN`; ``"rts-other"`` or ``"rti"`` for a return that
    took another frame or address; ``"pull"`` where SP rose above the call's frame by no
    return; else one of :data:`STAYS`."""
    if mpu.jammed:
        return "jam"
    if mpu.sp < start:
        return "cycles"
    op = mpu.memory[last]
    if op == RTS:
        return OWN if (mpu.sp, mpu.pc) == (start, HOME) else "rts-other"
    return "rti" if op == RTI else "pull"


def calls(mpu, play, limit, max_cycles=flow_survey.MAX_CYCLES):
    """``(counts, firsts)`` of up to ``limit`` calls of ``play`` on ``mpu``, to the first that
    does not return: the calls of each :func:`kind`, and per kind but :data:`OWN` its first
    call's record (``call``, ``last`` PC and ``op``, ``pc`` and ``sp`` left, ``lifted`` the SP
    above the call's start, ``ahead`` the bytes at ``pc``)."""
    counts, firsts = collections.Counter(), {}
    for call in range(limit):
        start = mpu.sp
        trace = mpu.run_to_rts_traced(play, 0, max_cycles)
        last = int(trace.pc[-1])
        how = kind(mpu, start, last)
        counts[how] += 1
        if how != OWN and how not in firsts:
            ahead = bytes(mpu.memory[(mpu.pc + i) & 0xFFFF] for i in range(AHEAD))
            firsts[how] = {
                "call": call,
                "last": last,
                "op": int(mpu.memory[last]),
                "pc": int(mpu.pc),
                "sp": int(mpu.sp),
                "lifted": int(mpu.sp) - start,
                "ahead": ahead.hex(),
            }
        if how in STAYS:
            break
    return dict(counts), firsts


def run(conn, job):
    """A contained run of ``job`` (path, calls, GiB, states spec, states at most), sent on
    ``conn``: per state its :func:`calls`."""
    path, limit, memory, spec, most = job
    from jennings.coverage import components  # pylint: disable=import-outside-toplevel

    play, states = flow_survey.prelude(path, memory, spec)
    conn.send({"stage": "state", "play": play, "songs": len(states)})
    out = []
    for state in states[:most]:
        counts, firsts = calls(components.machine(state), play, limit)
        out.append({"counts": counts, "firsts": firsts})
    conn.send({"stage": "done", "play": play, "songs": len(states), "states": out})


def tune(path, opts, ctx):
    """The record of one tune: its states' calls, or why the run gave none."""
    job = (str(path), opts.calls, opts.memory, opts.states, opts.most)
    rec = flow_survey.contained(job, opts.wall, ctx, run)
    return {"path": str(path), **rec}


def kinds(row):
    """The calls of each kind over the states of the record ``row``."""
    out = collections.Counter()
    for state in row.get("states", ()):
        out.update(state["counts"])
    return out


def tally(rows):
    """Lines of text: the tunes and calls of each kind, the instructions that end calls by a
    pull, and each tune with a call that did not end by the RTS of its own frame."""
    done = [r for r in rows if r.get("stage") == "done"]
    out = [f"{len(rows)} tunes, {len(done)} run to the end"]
    tunes, total, ops = collections.Counter(), collections.Counter(), collections.Counter()
    plain = 0
    for r in done:
        got = kinds(r)
        total.update(got)
        tunes.update(got.keys())
        plain += set(got) == {OWN}
        for state in r["states"]:
            if "pull" in state["firsts"]:
                ops[state["firsts"]["pull"]["op"]] += 1
    for name, n in sorted(tunes.items()):
        out.append(f"  {n:6d} tunes  {total[name]:10d} calls  {name}")
    out.append(f"  {plain:6d} tunes with no other kind than {OWN}")
    out.append("pulls by opcode: " + ", ".join(f"${op:02X} {n}" for op, n in sorted(ops.items())))
    for r in done:
        odd = {k: v for k, v in kinds(r).items() if k != OWN}
        if odd:
            first = {k: v for s in reversed(r["states"]) for k, v in s["firsts"].items()}
            shown = "; ".join(
                f"{k} {n} (call {first[k]['call']}, ${first[k]['last']:04X} op "
                f"${first[k]['op']:02X}, to ${first[k]['pc']:04X}, SP +{first[k]['lifted']}, "
                f"ahead {first[k]['ahead']})"
                for k, n in sorted(odd.items())
            )
            out.append(f"{r['path']}: {shown}")
    for r in rows:
        if r.get("stage") != "done":
            out.append(f"{r['path']}: no result ({r.get('why')}, at {r.get('stage')})")
    return out


def _more(parser):
    """``parser`` given the calls of each state and the states of a tune at most."""
    parser.add_argument("--calls", type=int, default=3000, help="calls of each state")
    parser.add_argument("--most", type=int, default=8, help="states of a tune at most")


def main(argv=None):
    """Command line entry."""
    return flow_survey.sampled(__doc__, 300, tune, tally, argv, _more)


if __name__ == "__main__":
    sys.exit(main())
