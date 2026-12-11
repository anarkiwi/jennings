"""jennings.coverage.facts: run facts proven by the flow of an entry's calls."""

import threading
import time
import types

import numpy as np
import pytest

import helpers as H
from jennings import kept, memo
from jennings.coverage import components as C
from jennings.coverage import facts as F
from jennings.memory import NATIVE

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

#: A song position of period 5 and two sweeps of periods 7 and 11 that nothing follows, each
#: reading a table at its value; a byte stored before it is loaded; a count nothing reads.
SWEEPS = """
init:
    rts
play:
    inc count
    inc pos
    lda pos
    cmp #5
    bne +
    lda #0
    sta pos
+   ldx pos
    lda song,x
    sta tmp
    lda tmp
    sta $b400
    inc swa
    lda swa
    cmp #7
    bne +
    lda #0
    sta swa
+   ldx swa
    lda wave,x
    sta $b401
    inc swb
    lda swb
    cmp #11
    bne +
    lda #0
    sta swb
+   ldx swb
    lda wave,x
    sta $b402
    rts
song !byte 1, 2, 3, 4, 5
wave !byte 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
pos !byte 0
swa !byte 0
swb !byte 0
tmp !byte 0
count !byte 0
"""
#: The first repeat of the three counters together, and of the whole state with the count.
JOINT, WHOLE = 5 * 7 * 11, 5 * 7 * 11 * 256
SAME = ("accesses", "executed", "edges", "cells", "scratch", "slots", "bases")


def _player(src=SWEEPS):
    ram, syms = H.image(src)
    return bytes(ram), syms


def _both(ram, play, values=True):
    """The facts of ``ram`` as :func:`facts.certify` proves them and by the certificate."""
    return F.certify([ram], play, values=values), F.certify(
        [ram], play, values=values, memo_limit=0
    )


@pytest.mark.parametrize("quick,route,calls", [(64, "kept", 64), (1024, "fed", JOINT)])
def test_the_flow_proves_what_the_certificate_proves(monkeypatch, quick, route, calls):
    monkeypatch.setattr(F, "QUICK", quick)
    ram, syms = _player()
    assert F.closure(ram, syms["play"], limit=quick) is None
    flow = F.flowed(ram, syms["play"])
    assert (flow.route, flow.calls) == (route, calls)
    got, want = _both(ram, syms["play"])
    assert got.proven == {syms["play"]: "flow"} and want.proven == {syms["play"]: "certificate"}
    rec = got.certificates[0]
    assert (rec["how"], rec["route"], rec["calls"], rec["ok"]) == ("flow", route, calls, True)
    assert rec["slots_by"] == "flow" and not rec["slots_open"] and not rec["cells_open"]
    for name in SAME:
        assert getattr(got, name) == getattr(want, name), name
    assert got.scratch == frozenset({syms["tmp"]})
    assert set(rec["live"]) == {f"{syms[c]:04x}" for c in ("pos", "swa", "swb", "count")}


def test_a_state_that_closes_within_the_quick_calls_is_proven_by_its_closure(monkeypatch):
    ram, syms = _player()
    assert F.certify([ram], syms["play"]).proven == {syms["play"]: "closure"}
    monkeypatch.setattr(F, "QUICK", WHOLE - 1)
    assert F.certify([ram], syms["play"]).proven == {syms["play"]: "flow"}


def test_no_flow_is_tried_past_a_memo_limit_within_the_quick_calls(monkeypatch):
    monkeypatch.setattr(F, "QUICK", 64)
    monkeypatch.setattr(F, "flowed", None)
    ram, syms = _player()
    for memo_limit, how in ((0, "certificate"), (64, "certificate")):
        got = F.certify([ram], syms["play"], memo_limit=memo_limit)
        assert got.proven == {syms["play"]: how}


#: :data:`SWEEPS` with the first sweep's value an immediate operand a store patches with the
#: count, which nothing reads as an address.
PATCHED = SWEEPS.replace("+   ldx swa\n    lda wave,x", "+   lda count\n    sta at+1\nat  lda #0")


def test_values_a_flow_does_not_give_are_taken_by_the_routes_after_it(monkeypatch):
    monkeypatch.setattr(F, "QUICK", 64)
    ram, syms = _player(PATCHED)
    play = syms["play"]
    assert F.flowed(ram, play) is not None
    plain, want = _both(ram, play, values=False)
    assert plain.proven == {play: "flow"}
    assert (plain.accesses, plain.edges) == (want.accesses, want.edges)
    got, want = _both(ram, play)
    assert got.proven == {play: "closure"} and syms["at"] + 1 in got.cells
    for name in SAME:
        assert getattr(got, name) == getattr(want, name), name


def test_a_unit_meeting_a_situation_the_calls_did_not_is_no_flow(monkeypatch):
    ram, syms = _player()
    play = syms["play"]
    assert F.flowed(ram, play, learn=64).route == "kept"
    assert F.flowed(ram, play, learn=8) is None
    monkeypatch.setattr(F, "QUICK", 8)
    assert F.certify([ram], play, memo_limit=2 * WHOLE).proven == {play: "closure"}


def test_a_flow_whose_slots_do_not_join_gives_no_values(monkeypatch):
    monkeypatch.setattr(F, "QUICK", 64)
    ram, syms = _player()
    play = syms["play"]
    flow = F.flowed(ram, play)
    assert F._flow_values(ram, play, flow, (), F.MAX_CYCLES) is not None
    more = {**flow.accesses, (syms["play"], False): frozenset({0x4000})}
    wider = F.Flowed(flow.calls, more, flow.edges, flow.route)
    assert F._flow_values(ram, play, wider, (), F.MAX_CYCLES) is None


def test_a_play_that_loads_an_input_or_does_not_return_has_no_flow(monkeypatch):
    monkeypatch.setattr(F, "QUICK", 64)
    ram, syms = _player(SWEEPS.replace("    inc count\n", "    inc count\n    lda $b012\n"))
    assert F.flowed(ram, syms["play"], inputs=((H.IO.start, H.IO.stop),)) is None
    ram, syms = _player(SWEEPS.replace("    rts\nsong", "-   jmp -\nsong"))
    assert F.flowed(ram, syms["play"], max_cycles=5000) is None


#: Entry ``$1000``: ``a`` is stored on both arms of a branch before its load, ``b`` on one
#: arm only, ``c`` is stepped in place before it is stored, ``d`` is stored at an index that
#: also reaches ``e``.
ARMS = """
    lda sel
    beq +
    sta a
    sta b
    jmp ++
+   sta a
++  lda a
    lda b
    inc c
    sta c
    lda c
    ldx sel
    sta d,x
    lda d
    rts
sel !byte 0
a !byte 0
b !byte 0
c !byte 0
d !byte 0
e !byte 0
"""


def test_a_byte_is_dead_where_every_path_to_its_loads_stores_it_alone_first():
    ram, syms = H.image(ARMS)
    ram[syms["sel"]] = 1
    taken = F.certify([bytes(ram)], 0x1000, memo_limit=0)
    ram[syms["sel"]] = 0
    other = F.certify([bytes(ram)], 0x1000, memo_limit=0)
    accesses = {
        k: taken.accesses.get(k, frozenset()) | other.accesses.get(k, frozenset())
        for k in {*taken.accesses, *other.accesses}
    }
    both = F.Facts(accesses, taken.executed | other.executed, taken.edges | other.edges)
    cand = np.zeros(0x10000, bool)
    cand[[syms[n] for n in "abcd"]] = True
    dead, live = F.stored_first(0x1000, both, cand)
    assert dead == [syms["a"]] and live == [syms[n] for n in "bcd"]
    one = F.Facts(taken.accesses, taken.executed, taken.edges)
    assert F.stored_first(0x1000, one, cand)[0] == [syms["a"], syms["b"]]


#: A count of five bytes: its whole state repeats at no call a test waits for.
LONG = """
play:
    inc count
    bne +
    inc count+1
    bne +
    inc count+2
    bne +
    inc count+3
    bne +
    inc count+4
+   rts
count !byte 0, 0, 0, 0, 0
"""


def test_the_later_route_is_stopped_once_the_first_gives_a_result():
    began = threading.Event()

    def later():
        began.set()
        return "later"

    assert F._beside(lambda: began.wait(5) and None, later) == (None, "later")
    ram, syms = _player(LONG)
    started = threading.Event()

    def endless():
        started.set()
        return F.closure(ram, syms["play"], limit=1 << 40)

    assert F._beside(lambda: started.wait(5) and time.sleep(0.2) or "first", endless) == (
        "first",
        None,
    )
    with pytest.raises(ZeroDivisionError):
        F._beside(lambda: started.wait(5) and time.sleep(0.2) or 1 // 0, endless)


def test_a_flow_takes_the_far_route_within_the_calls_given():
    ram, syms = _player()
    play = syms["play"]
    assert F.flowed(ram, play, learn=4) is None and F.flowed(ram, play, learn=4, far=64) is None
    far, want = F.flowed(ram, play, learn=4, far=1024), F.flowed(ram, play, learn=1024)
    assert far.route == "fed-far" and far.calls >= JOINT
    assert (far.accesses, set(far.edges)) == (want.accesses, set(want.edges))


@pytest.mark.parametrize("values", [False, True])
def test_a_state_its_certificate_refuses_is_proven_by_its_far_flow(monkeypatch, values):
    ram, syms = _player()
    play = syms["play"]
    want = F.certify([ram], play, values=values, memo_limit=0)
    monkeypatch.setattr(F, "QUICK", 4)

    def refuse(*_a, **_k):
        raise F.Unproven("no cover point")

    monkeypatch.setattr(F, "certificate", refuse)
    with pytest.raises(F.Unproven):
        F.certify([ram], play, values=values, memo_limit=4)
    got = F.certify([ram], play, values=values, memo_limit=1024)
    rec = got.certificates[0]
    assert got.proven == {play: "flow"} and (rec["how"], rec["route"]) == ("flow", "fed-far")
    for name in SAME:
        assert getattr(got, name) == getattr(want, name), name


def test_a_state_depending_on_input_is_not_tried_by_its_far_flow(monkeypatch):
    ram, syms = _player()
    monkeypatch.setattr(F, "QUICK", 4)
    monkeypatch.setattr(F, "flowed", lambda *a, **k: 1 // 0 if k.get("far") else None)

    def refuse(*_a, **_k):
        raise F.Dependent(syms["play"], ())

    monkeypatch.setattr(F, "certificate", refuse)
    with pytest.raises(F.Dependent):
        F.certify([ram], syms["play"], memo_limit=1024)


def test_the_far_flow_is_tried_before_the_certificate_searches_segments(monkeypatch):
    ram, syms = _player()
    play = syms["play"]
    want = F.certify([ram], play, memo_limit=0)
    monkeypatch.setattr(F, "QUICK", 4)
    asked, whole = [], F.certificate

    def needs_segments(*a, segments=True, **k):
        asked.append(segments)
        if not segments:
            raise F.Segmenting("needs segments")
        return whole(*a, **k)

    monkeypatch.setattr(F, "certificate", needs_segments)
    got = F.certify([ram], play, memo_limit=1024)
    assert got.proven == {play: "flow"} and asked == [False]
    monkeypatch.setattr(F, "flowed", lambda *a, **k: None)
    asked.clear()
    got = F.certify([ram], play, memo_limit=1024)
    assert got.proven == {play: "certificate"} and asked == [False, True]
    assert (got.accesses, got.edges) == (want.accesses, want.edges)
    asked.clear()
    F.certify([ram], play, memo_limit=4)
    assert asked == [True]


def test_a_certificate_without_segments_stops_where_it_would_search_them():
    ram, syms = _player()
    with pytest.raises(F.Segmenting, match="needs segments"):
        F.certificate(ram, syms["play"], limit=64, segments=False)
    with pytest.raises(F.Unproven) as got:
        F.certificate(ram, syms["play"], limit=64)
    assert not isinstance(got.value, F.Segmenting)


#: A core counter of period 8 steps ``u`` (period 3) and ``w`` (period 4) at its wrap; ``w``
#: decides whether a load indexed by ``u``, read before that branch, runs.
GATED = """
play:
    inc k
    lda k
    and #7
    sta k
    bne +
    ldx u
    inx
    cpx #3
    bne ++
    ldx #0
++  stx u
    ldx w
    inx
    cpx #4
    bne ++
    ldx #0
++  stx w
+   ldy u
    lda w
    bne +
    lda tab,y
    sta out
+   rts
k !byte 0
u !byte 0
w !byte 0
tab !byte 1, 2, 3, 4
out !byte 0
"""


@pytest.mark.parametrize("learn", [32, 40, 48, 64])
def test_a_unit_deciding_whether_another_units_site_runs_is_joined_with_it(learn):
    ram, syms = _player(GATED)
    play, tab = syms["play"], syms["tab"]
    m = C.machine(ram)
    acc = m.orbit(play, 0, 100000, 100000)[2]
    real = {int(a) & 0xFFFF for a in acc if tab <= int(a) & 0xFFFF < tab + 4}
    assert real == {tab, tab + 1, tab + 2}
    got = F.flowed(ram, play, learn=learn)
    if got is not None:
        load = next(q for (q, st), at in got.accesses.items() if not st and at & real)
        assert got.accesses[(load, False)] == real
    state, kw = C.machine(ram), {"acc": 0, "max_cycles": 100000}
    comps = memo._learned(state, play, learn, [range(0xB000, 0xC000)], kw, {})[0]
    units = kept.units(comps)[1]
    assert [sorted(u.cells) for u in units] == [[syms["u"], syms["w"]]]


def test_whether_a_site_runs_is_decided_with_the_calls_ending_at_the_exit():
    ram, syms = _player(GATED.replace("+   rts\nk !byte", "+   jsr done\ndone rts\nk !byte"))
    state, kw = C.machine(ram), {"acc": 0, "max_cycles": 100000}
    comps = memo._learned(state, syms["play"], 32, [range(0xB000, 0xC000)], kw, {})[0]
    assert comps.exits == (syms["done"],) and (syms["done"], syms["done"]) in comps.edges
    gated = kept.gates(comps)
    load = next(q for (q, kind), v in comps.sites.items() if kind == C.LOAD and syms["u"] in v)
    assert syms["w"] in gated[load]
    assert kept.gates(types.SimpleNamespace(edges=frozenset(), sites={})) == {}
