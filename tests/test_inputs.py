"""jennings.coverage.inputs: loads of inputs made again with every other byte, by both routes."""

import dataclasses
import json
import random

import numpy as np
import pytest

import test_components as T
import test_driven as TD
from helpers import IO
from jennings.coverage import certificate as V
from jennings.coverage import components as C
from jennings.coverage import inputs as I
from jennings.coverage import segments as S
from jennings.memory import NATIVE

native = pytest.mark.skipif(not NATIVE, reason="native core not built")

PLAY = T.PLAY
#: The input ranges the routines below read: ``$B41B``-``$B41C`` and its mirrors to ``$B7FF``.
NOISE = tuple((a, a + 2) for a in range(0xB41B, 0xB800, 0x20))
#: The stack page and the I/O block hold no state from call to call.
EXCLUDE = (C.STACK, IO)
#: A counter of period 4 that indexes a table: every routine below has a cover of 4 calls.
TICK = """
    ldx c
    lda tab,x
    sta $b400
    inx
    txa
    and #3
    sta c
    rts
c    !byte 0
flag !byte 0
seed !byte 0
tab  !byte 1, 2, 3, 4
"""
#: Per routine, its body before :data:`TICK` and what a load of an input changes (None: nothing).
ROUTINES = {
    "store": ("lda $b41b\n sta $b40f", None),
    "branch": ("lda $b41b\n bpl +\n lda #1\n sta $b404\n+", "edge"),
    "state": ("lda flag\n beq +\n inc $b401\n+ lda $b41b\n and #1\n sta flag", "state"),
    "index": ("lda $b41b\n and #3\n tax\n lda tab,x\n sta $b401", "access"),
    "twice": ("lda $b41b\n sta $b40f\n lda $b43c\n sta $b401", None),
    "apart": ("lda $b41b\n sta $b40f\n lda $b41b\n and #1\n sta flag", "state"),
    "both": ("lda $b41b\n and $b41b\n sta seed", "state"),
    "back": ("lda $b40f\n sta seed\n lda $b41b\n sta $b40f", "reached"),
}
#: Per dependent routine: the offset of the load that depends, and of where it shows.
SITES = {
    "branch": (0, 3),
    "state": (8, 0),
    "index": (0, 6),
    "apart": (6, 0),
    "both": (0, 0),
    "back": (6, 0),
}
#: A sweep's byte given an input's low bit: an input that reaches a driven group.
INPUT_W = "    lda $b41b\n    and #1\n    ora w\n    sta w"


def routine(name):
    return T.image(" " + ROUTINES[name][0] + "\n" + TICK)[0]


def scripts():
    """Input scripts: a byte per read, as hardware might give them."""
    rng = random.Random(7)
    count = iter(range(1 << 30))
    return (lambda: 0, lambda: 0xFF, lambda: rng.randrange(256), lambda: next(count) & 0xFF)


def brute(ram, calls, script):
    """``(access keys, edge keys)`` of ``calls`` calls, each load of an input ``script()``."""
    m = C.machine(ram)
    m.memory.subscribe_to_read(I.addresses(NOISE), lambda _addr: script())
    acc, edges = set(), set()
    for _ in range(calls):
        trace, log = m.run_to_rts_accesses(PLAY, 0, C.MAX_CYCLES)
        pcs = list(trace.pc)
        edges |= {p << 16 | q for p, q in zip(pcs, pcs[1:])}
        acc |= set(log.tolist())
    return acc, edges


def claimed(cert):
    keys = np.union1d(V._access_keys(cert.accesses), I.load_keys(cert.reads))
    return set(keys.tolist()), set(V._edge_keys(cert.edges).tolist())


def segmented(ram, **kw):
    return V.by_segments(ram, PLAY, 5000, learn=64, exclude=EXCLUDE, **kw)[0]


@native
@pytest.mark.parametrize("name", ROUTINES)
def test_without_inputs_a_load_of_an_input_is_assumed_or_refused_never_ram(name):
    ram = routine(name)
    cert = V.certify(ram, PLAY, 5000, learn=64, exclude=EXCLUDE)
    assert isinstance(cert, V.Certificate) and cert.calls == 4 and not cert.reads
    got = V.verify(ram, cert)
    assert got.ok and 0xB41B in got.assumed and not got.reads
    with pytest.raises(S.Refused, match="reads volatile \\$B4"):
        segmented(ram)


@native
@pytest.mark.parametrize("route", ["joint", "segments"])
@pytest.mark.parametrize("name", ROUTINES)
def test_a_load_of_an_input_is_given_only_where_it_reaches_only_volatile_stores(name, route):
    ram, change = routine(name), ROUTINES[name][1]
    if route == "joint":
        cert = V.certify(ram, PLAY, 5000, learn=64, exclude=EXCLUDE, inputs=NOISE)
        assert isinstance(cert, V.Certificate)
    elif name == "back":
        with pytest.raises(S.Refused, match="reads volatile \\$B40F"):
            segmented(ram, inputs=NOISE)
        return
    else:
        cert = segmented(ram, inputs=NOISE)
    assert cert.inputs == NOISE and cert.calls == 4
    assert not I.split(cert.accesses, NOISE)[1]
    assert {a for _, a in cert.reads} <= {0xB41B, 0xB43C}
    got = V.verify(ram, cert)
    assert got.reads == cert.reads
    if change is None:
        assert got.ok and not got.dependent and got.forks > 0 and not got.assumed, got.detail
        assert (PLAY, 0xB41B, 0xB40F) in got.reached
        seen = [brute(ram, 4 * cert.calls, script) for script in scripts()]
        assert all(s == claimed(cert) for s in seen), "every input script makes the claims"
        return
    pc, at = SITES[name]
    assert not got.ok and got.failed == "inputs"
    first = got.dependent[0]
    assert (first.pc, first.address, first.change) == (PLAY + pc, 0xB41B, change)
    assert first.detail == got.detail and first.detail.startswith("the read at $%04X" % (PLAY + pc))
    if change in ("edge", "access", "reached"):
        assert first.at == PLAY + at
    if change in ("edge", "access"):
        mine = claimed(cert)
        outside = [brute(ram, 16, script) for script in scripts()]
        assert any(not (a <= mine[0] and e <= mine[1]) for a, e in outside)


@native
def test_a_load_of_an_input_that_steers_a_later_call_makes_what_the_claim_lacks():
    ram = routine("state")
    cert = V.certify(ram, PLAY, 5000, learn=64, exclude=EXCLUDE, inputs=NOISE)
    acc, edges = brute(ram, 16, lambda: 1)
    assert not (edges <= claimed(cert)[1] and acc <= claimed(cert)[0])


VOICE_LOOP = """
    ldx #1
loop inc pos,x
    lda pos,x
    cmp len,x
    bne +
    lda #0
    sta pos,x
+   tay
    lda tab,y
    sta $b400,x
{body}
    dex
    bpl loop
    rts
pos !byte 0, 0
len !byte 29, 31
skew !byte 0, 0
tab !fill 32, 0
"""


@native
@pytest.mark.parametrize(
    "body, change",
    [
        (" lda $b41b\n sta $b402,x\n lda #0", None),
        (" lda $b41b\n and #1\n sta skew,x\n lda #0", "state"),
    ],
)
def test_a_load_of_an_input_in_a_segment_is_made_again_within_the_segment(body, change):
    ram, s = T.image(VOICE_LOOP.format(body=body))
    cert = segmented(ram, inputs=NOISE)
    assert s["loop"] in cert.cuts and cert.calls < 29 * 31
    got = V.verify(ram, cert)
    if change is None:
        assert got.ok and got.forks > 0 and not got.dependent, got.detail
        assert all(
            seen == claimed(cert) for seen in (brute(ram, 2 * cert.calls, f) for f in scripts())
        )
    else:
        assert got.failed == "inputs" and got.dependent[0].change == "state"
        assert got.dependent[0].location in (s["skew"], s["skew"] + 1)


@native
def test_the_inputs_are_the_certificates_and_reads_are_never_accesses():
    ram = routine("store")
    cert = V.certify(ram, PLAY, 5000, learn=64, exclude=EXCLUDE, inputs=NOISE)
    assert V.from_dict(json.loads(json.dumps(cert.to_dict()))) == cert
    assert V.verify(ram, cert, inputs=NOISE).ok
    got = V.verify(ram, cert, inputs=())
    assert got.failed == "input" and got.detail == "the inputs are not those certified"
    load = {**cert.accesses, (cert.reads[0][0], C.LOAD): (0xB41B,)}
    got = V.verify(ram, dataclasses.replace(cert, accesses=load))
    assert got.failed == "input" and "among the accesses" in got.detail
    got = V.verify(ram, dataclasses.replace(cert, reads=((PLAY, 0x2000),)))
    assert got.failed == "input" and got.detail == "a read is of an input"
    got = V.verify(ram, dataclasses.replace(cert, reads=()))
    assert got.failed == "accesses" and got.detail.endswith("$B41B is not certified")
    assert V.closure(ram, cert, 1000).ok
    with pytest.raises(ValueError, match="inputs"):
        V.closure(ram, cert, 1000, inputs=())


@native
def test_runs_made_again_past_their_bound_fail_the_replay(monkeypatch):
    ram = routine("store")
    cert = V.certify(ram, PLAY, 5000, learn=64, exclude=EXCLUDE, inputs=NOISE)
    monkeypatch.setattr(I, "MAX_FORKS", 100)
    got = V.verify(ram, cert)
    assert got.failed == "replay" and "runs made again" in got.detail


def test_reads_left_in_a_loaded_volatile_or_in_a_segment_made_again_are_dependent():
    reads = I.Reads(
        sites=((0x1000, 0xB41B), (0x1010, 0xB41B), (0x1020, 0xB41B)),
        segments=((0x1010, 0xB41B, 1), (0x1020, 0xB41B, 2)),
        dependent=(I.Dependent(0x1020, 0xB41B, "state", location=0x2000),),
        reached=((0x1000, 0xB41B, 0xB418), (0x1010, 0xB41B, 0xB40F)),
        forks=255,
        windows=3,
        alike=0,
        exhausted=False,
    )
    keys = [0x1030 << 17 | 0xB418, 0x1040 << 17 | 1 << 16 | 0xB40F]
    got = I.dependent(reads, keys, again={1, 2})
    assert [(d.pc, d.change) for d in got] == [
        (0x1000, "reached"),
        (0x1010, "made again"),
        (0x1020, "state"),
    ]
    assert got[0].at == 0x1030 and got[0].location == 0xB418
    assert I.dependent(reads, [], ()) == reads.dependent


def test_accesses_split_into_data_and_loads_of_inputs():
    acc = {(0x1000, C.LOAD): (0xB41B, 0xB41C, 0xB41D), (0x1003, C.STORE): (0xB41B,)}
    got, reads = I.split(acc, ((0xB41B, 0xB41D),))
    assert got == {(0x1000, C.LOAD): (0xB41D,), (0x1003, C.STORE): (0xB41B,)}
    assert reads == ((0x1000, 0xB41B), (0x1000, 0xB41C))
    assert I.split(acc, ()) == (acc, ())
    assert I.addresses(NOISE)[:3] == [0xB41B, 0xB41C, 0xB43B]
    assert len(I.addresses(NOISE)) == 64


@native
@pytest.mark.parametrize("name", ["store", "branch"])
def test_checking_in_parts_is_checking_in_one(name, monkeypatch):
    ram = routine(name)
    whole = I.check(ram, PLAY, 4096, NOISE, volatile=(IO,))
    monkeypatch.setattr(C, "CHUNK", 1024)
    parts = I.check(ram, PLAY, 4096, NOISE, volatile=((0xB000, 0xC000),))
    assert (parts.sites, parts.reached) == (whole.sites, whole.reached)
    assert [(d.pc, d.change, d.call) for d in parts.dependent] == [
        (d.pc, d.change, d.call) for d in whole.dependent
    ]
    if not whole.dependent:
        assert parts.windows == whole.windows == 4096 and parts.alike <= whole.alike


def _driven(ram, cells):
    """The :class:`~V.Segmented` of 500 calls with ``cells`` driven over the tuples they hold."""
    rows = C.trajectory(ram, PLAY, list(cells), 2000)
    tuples = (tuple(map(tuple, np.unique(rows, axis=0).tolist())),)
    given = {"driven": (cells,), "tuples": tuples}
    return _examined(ram, 500, (), 0, given)


def _examined(ram, calls, cuts, lead, given):
    """The :class:`~V.Segmented` :func:`S.examine` bears out, ``given`` its free locations,
    values, driven groups and tuples."""
    found = S.examine(ram, PLAY, calls, cuts, lead=lead, inputs=NOISE, **given)
    accesses, reads = I.split(V._accesses(found.trace.accesses), NOISE)
    return V.Segmented(
        state=V.state_digest(ram),
        pc=PLAY,
        acc=0,
        max_cycles=C.MAX_CYCLES,
        remap=None,
        volatile=((0xB000, 0xC000),),
        cuts=tuple(cuts),
        lead=lead,
        free=tuple(given.get("free", ())),
        values=tuple(sorted(given.get("values", {}).items())),
        starts=found.trace.starts,
        cycles=found.cycles,
        feed=found.feed,
        calls=found.trace.lead + found.trace.calls,
        accesses=accesses,
        edges=V._edges(found.trace.edges),
        driven=given.get("driven", ()),
        tuples=given.get("tuples", ()),
        inputs=NOISE,
        reads=reads,
    )


@native
@pytest.mark.parametrize(
    "after, ok", [("    lda $b41b\n    sta $b40f\n    lda #0", True), (INPUT_W, False)]
)
def test_an_input_that_reaches_a_driven_group_is_refused(after, ok):
    ram, s = TD.image(TD.SWEEP, after=after)
    cert = _driven(ram, (s["dir"], s["w"]))
    assert cert.reads
    got = V.verify(ram, cert)
    assert got.ok == ok, got.detail
    if not ok:
        first = got.dependent[0]
        assert (first.change, first.location) == ("state", s["w"])


@native
def test_a_load_of_an_input_in_a_segment_made_again_with_free_values_is_dependent():
    body = " lda $b41b\n sta $b402,x\n lda skew\n eor #1\n sta skew\n lda #0"
    ram, s = T.image(VOICE_LOOP.format(body=body))
    free = {"free": ((1, s["skew"]), (2, s["skew"])), "values": {s["skew"]: (0, 1)}}
    cert = _examined(ram, 2000, (s["loop"],), 0, free)
    got = V.verify(ram, cert)
    assert got.failed == "inputs", got.detail
    assert {d.change for d in got.dependent} == {"made again"}
    assert "whose runs are made again" in got.detail


@native
def test_the_tool_certifies_with_the_given_inputs(tmp_path, capsys):
    import cover_verify  # pylint: disable=import-outside-toplevel

    path = tmp_path / "store.bin"
    path.write_bytes(bytes(routine("store")))
    given = ["--inputs", "b41b:b41d", "--inputs", "b43b:b43d"]
    given += ["--exclude", "100:200", "--exclude", "b000:c000"]
    cover_verify.main([str(path), "--pc", "1000", *given])
    cover_verify.main([str(path), "--pc", "1000", *given, "--segments", "--limit", "5000"])
    rows = [r for r in capsys.readouterr().out.splitlines() if str(path) in r]
    assert len(rows) == 2 and all("| ok |" in r for r in rows)


def test_parts_join_each_site_at_its_first_call():
    row = (0x1000, 0xB41B, 3, 0x80, "edge", 0x1003, 0x1005, 0x100A, 0)
    later = (0x1000, 0xB41B, 1, 0x01, "state", 0, 0, 0, 0x10000)
    base = {"reads": [(0x1000, 0xB41B)], "segments": [], "reached": [(0x1000, 0xB41B, 0xB40F)]}
    more = {"forks": 255, "windows": 2, "alike": 1, "exhausted": False}
    parts = [{**base, **more, "depends": [row]}, {**base, **more, "depends": [later]}]
    got = I._joined(parts, [0, 10])
    assert got.sites == ((0x1000, 0xB41B),) and got.reached == ((0x1000, 0xB41B, 0xB40F),)
    assert (got.forks, got.windows, got.alike, got.exhausted) == (510, 4, 2, False)
    first = got.dependent[0]
    assert (first.call, first.change, first.at) == (3, "edge", 0x1003)
    assert first.detail == (
        "the read at $1000 of $B41B as $80: control goes from $1003 to $1005, not $100A"
    )
    got = I._joined([{**base, **more, "depends": [later]}], [5])
    assert got.dependent[0].detail.endswith("A holds otherwise") and got.dependent[0].call == 6


def test_load_keys_and_loads_of_inputs():
    keys = I.load_keys(((0x1000, 0xB41B), (0x1003, 0xB43C)))
    assert keys.tolist() == [0x1000 << 17 | 0xB41B, 0x1003 << 17 | 0xB43C]
    acc = np.append(keys, 0x1006 << 17 | 1 << 16 | 0xB41C)
    assert I.loads_of(acc, NOISE).tolist() == [0xB41B, 0xB43C]
    assert I.load_keys(()).size == 0


def test_an_input_tainting_a_site_or_a_value_is_seen():
    site = np.array([(0x1000 << 2) << C.SITE_BITS | 0xB41B], np.uint64).tobytes()
    dep = np.array([0x2000 << 32 | 0xB41C], np.uint64).tobytes()
    none = np.zeros(0, np.uint64).tobytes()
    assert I.tainted({"sites": site, "deps": none}, NOISE)
    assert I.tainted({"sites": none, "deps": dep}, NOISE)
    assert not I.tainted({"sites": none, "deps": dep}, ((0xB000, 0xB100),))


@pytest.mark.parametrize(
    "found, failed",
    [
        ({}, None),
        ({"exhausted": True}, "replay"),
        ({"dependent": (I.Dependent(0x1000, 0xB41B, "edge", detail="why"),)}, "inputs"),
    ],
)
def test_a_check_is_verdict_fields(found, failed, monkeypatch):
    reads = I.Reads((), (), (), ((0x1000, 0xB41B, 0xB40F),), 255, 1, 0, False)
    reads = dataclasses.replace(reads, **found)
    calls = []

    def check(*args, **kw):
        calls.append((args, kw))
        return reads

    monkeypatch.setattr(I, "check", check)
    cert = V.Certificate("", 0x1000, 0, 99, (), None, (), 0, 4, {}, (), inputs=NOISE)
    got, seen = I.verified(
        b"", cert, (None, np.zeros(0, np.int64)), (((0xB000, 0xC000),), (), 0, ())
    )
    assert (got and got[0]) == failed and seen["forks"] == 255 and seen["reached"] == reads.reached
    assert failed != "inputs" or got[1] == "why"
    ((args, kw),) = calls
    assert args[1:] == (0x1000, 4, NOISE) and kw["volatile"] == ((0xB000, 0xC000),)
    assert kw["max_cycles"] == 99


def test_the_calls_are_checked_in_parts_each_with_its_share_of_the_lead(monkeypatch):
    made, ran, leads = [], [], [C.CHUNK + 5, 5, 0]

    class Part:  # pylint: disable=too-few-public-methods
        """A core check that records what it is made with and what it runs, the part it is
        known by its share of the lead, whatever thread makes it first."""

        def __init__(self, *args):
            made.append(args)
            self.k = leads.index(args[3])

        def checked(self):
            row = (0x1000, 0xB41B, 2, 0x80, "access", 0x1006, 0, 0, 0)
            reads = {"reads": [(0x1000, 0xB41B)], "segments": [(0x1000, 0xB41B, self.k)]}
            more = {"reached": [], "forks": 7, "windows": 1, "alike": 0, "exhausted": False}
            return {**reads, **more, "depends": [row] if self.k else []}

    class Core:  # pylint: disable=too-few-public-methods
        """A core that runs no call."""

        def check_inputs(self, check, *args):
            ran.append((check.k, args))
            return "sp"

    class Machine:  # pylint: disable=too-few-public-methods
        """A machine of a part."""

        _core = Core()

    monkeypatch.setattr(I, "Inputs", Part)
    monkeypatch.setattr(I.os, "sched_getaffinity", lambda _pid: range(3))
    monkeypatch.setattr(
        C, "starts", lambda state, pc, bounds, *run: [Machine() for _ in bounds[1:]]
    )
    got = I.check(b"", 0x1000, 3 * C.CHUNK, NOISE, cuts=(0x1010,), lead=C.CHUNK + 5)
    assert sorted(args[3] for args in made) == sorted(leads)
    assert {args[4] for args in made} == {I.MAX_FORKS // 3}
    assert all(args[2] == [0x1010] for args in made) and len(made[0][0]) == 64
    assert sum(args[-2] for _, args in ran) == 3 * C.CHUNK
    assert got.segments == tuple((0x1000, 0xB41B, k) for k in range(3)) and got.forks == 21
    assert got.dependent[0].call == C.CHUNK + 2, "the earliest part showing it, its calls on"


#: Per routine, a play leaving a register or flag of a hardware read otherwise at its return,
#: and the one a later call reads before writing it (None: none does).
RETURNS = {
    "load": ("lda $bc04\n sta $b400\n rts", None),
    "inc": ("inc $b020\n rts", None),
    "asl": ("asl $b418\n lda #0\n rts", None),
    "carry": ("bcc +\n inc $b401\n+ lda $bc04\n lsr\n sta $b400\n rts", "C"),
    "x": ("stx $b401\n ldx $bc04\n stx $b400\n rts", "X"),
}


@native
@pytest.mark.parametrize("name", RETURNS)
def test_a_register_held_otherwise_at_the_return_is_state_only_where_a_call_reads_it(name):
    body, live = RETURNS[name]
    ram = T.image(" " + body)[0]
    hardware = ((0xB000, 0xC000),)
    cert = V.certify(ram, PLAY, 1000, exclude=EXCLUDE, inputs=hardware)
    got = V.verify(ram, cert)
    assert got.reads == cert.reads and cert.reads
    if live is None:
        assert got.ok and not got.dependent, got.detail
        return
    first = got.dependent[0]
    assert not got.ok and got.failed == "inputs"
    assert (first.change, C.location(first.location)) == ("state", live), got.detail


def test_registers_held_otherwise_at_a_return_join_over_parts_where_some_part_reads_them():
    base = {"reads": [], "segments": [], "reached": [], "forks": 0, "windows": 0, "alike": 0}
    base["exhausted"] = False
    held = {**base, "depends": [], "pending": [(0x1000, 0xB41B, 3, 0x80, 1 << 8 | 1 << 9)]}
    reads = {**base, "depends": [], "pending": [], "live": 1 << 8}
    got = I._joined([{**held, "live": 0}, reads], [0, 10])
    ((d,),) = (got.dependent,)
    assert (d.call, d.value, d.location, d.change) == (3, 0x80, C.REG + 8, "state")
    assert not I._joined([{**held, "live": 0}], [0]).dependent
    assert I._joined([{**held, "live": 0}], [0], 1 << 9).dependent[0].location == C.REG + 9


@native
def test_the_registers_segments_read_before_writing_are_those_of_their_feeds():
    ram = T.image(" stx $b400\n lda #0\n rts")[0]
    regs = S.registers_fed(S.cut(ram, PLAY, 8, ()))
    assert regs & 1 << 1 and not regs & (1 | 1 << 9 | 1 << 14), "X, not A, Z or N"


@native
def test_a_register_only_a_segment_made_again_reads_before_writing_makes_a_return_state():
    body = " lda skew\n beq +\n clv\n+ lda ctr\n beq +\n bvc +\n inc $b40f\n+ lda #0"
    src = VOICE_LOOP.format(body=body)
    src = src.replace(
        "    ldx #1\n", "    lda ctr\n    eor #1\n    sta ctr\n    sta skew\n    ldx #1\n"
    )
    src = src.replace(
        "    bpl loop\n    rts\n", "    bpl loop\n    bit $b41b\n    rts\nctr !byte 0\n"
    )
    ram, s = T.image(src)
    free = {"free": ((1, s["skew"]),), "values": {s["skew"]: (0, 1)}}
    cert = _examined(ram, 2000, (s["loop"],), 0, free)
    assert S.registers_fed(S.cut(ram, PLAY, 8, (s["loop"],))) >> 13 & 1 == 0, "no call reads V"
    got = V.verify(ram, cert)
    assert got.failed == "inputs", got.detail
    first = got.dependent[0]
    assert (first.change, C.location(first.location)) == ("state", "V"), got.detail
