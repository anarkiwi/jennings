"""jennings.coverage.facts: run facts of an entry from its start states, proven by a certificate."""

import dataclasses

import numpy as np
import pytest

import helpers as H
from jennings.coverage import components as C
from jennings.coverage import facts as F
from jennings.memory import NATIVE

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

#: Init leaves a counter; play steps it through a table and stores the entry.
PLAYER = """
init:
    sta song
    lda #3
    sta pos
    rts
play:
    ldy pos
    lda tab,y
    sta out
    dec pos
    bpl +
    lda #3
    sta pos
+   rts
tab !byte 1, 2, 3, 4
pos !byte 0
out !byte 0
song !byte 0
"""

#: Play branching on a raster read into a RAM store: input steering more than hardware.
STEERED = """
init:
    rts
play:
    lda $d012
    beq +
    inc cell
+   rts
cell !byte 0
"""

#: Play patching an absolute operand from a table at a counter and stepping an immediate.
PATCHER = """
init:
    rts
play:
    lda pos
    clc
    adc #1
    and #3
    sta pos
    tax
    lda tab,x
    sta addr
    inc imm
    ldy tab
addr = * - 2
    lda #0
imm = * - 1
    rts
tab !byte 4, 5, 6, 7
pos !byte 0
"""

#: Play with a byte stored before every load, one loaded first on odd calls, one never stored.
SCRATCH = """
init:
    rts
play:
    inc pos
    lda pos
    sta tmp
    and #1
    beq +
    lda half
+   lda #5
    sta half
    lda tmp
    lda ro
    rts
pos !byte 0
tmp !byte 0
half !byte 0
ro !byte 0
"""

#: Play reads a 3-byte record at one index, a byte through init's per-song pointer, a counter.
RECORDS = """
init:
    clc
    adc #<tab
    sta $fb
    lda #>tab
    sta $fc
    rts
play:
    ldx pos
    lda rec,x
    sta $d400
    lda rec+1,x
    sta $d401
    lda rec+2,x
    sta $d402
    ldy half
    lda ($fb),y
    sta $d403
    inc half
    lda half
    and #1
    sta half
    txa
    clc
    adc #3
    cmp #9
    bcc +
    lda #0
+   sta pos
    rts
rec !byte 1, 2, 3, 4, 5, 6, 7, 8, 9
tab !byte 10, 11, 12
pos !byte 0
half !byte 0
"""

#: The ranges no state is carried in: all of I/O.
VOLATILE = ((0xD000, 0xE000),)


def _states(src, songs=(0,)):
    """(the state init leaves for each of `songs`, play, symbols) of player `src`."""
    ram, syms = H.image(src)
    out = []
    for song in songs:
        m = C.machine(ram)
        m.run_to_rts(syms["init"], song, F.MAX_CYCLES)
        out.append(bytes(m.memory))
    return out, syms["play"], syms


def _patched(src=PATCHER):
    """(state, play, certificate, facts, symbols) of the start song of `src`."""
    (image,), play, syms = _states(src)
    cert, _ = F.certificate(image, play, VOLATILE)
    return image, play, cert, F.certify([image], play, VOLATILE), syms


def test_certify_gives_each_state_its_accesses():
    """Play's facts from a state: the table's four reads through one site, the stores, song
    data the table alone; no values asked, none set."""
    (state,), play, syms = _states(PLAYER)
    facts = F.certify([state], play, VOLATILE)
    tab = syms["tab"]
    assert play in facts.executed and facts.proven == {play: "certificate"}
    assert facts.accesses[(play + 3, False)] == set(range(tab, tab + 4))
    assert facts.accesses[(play + 6, True)] == {syms["out"]}
    assert facts.states == (facts.accesses,) and facts.assumed == F.ASSUMED
    assert (play, play + 3) in facts.edges
    assert F.runs(F.song_data(facts, state)) == [[tab, tab + 3]]
    assert all(getattr(facts, n) is None for n in ("cells", "scratch", *F.SLOTS))
    (rec,) = facts.certificates
    assert rec["ok"] and rec["calls"] >= 4 and "cells" not in rec


def test_runs_are_inclusive_and_ascending():
    """Runs of a mask touching either end of memory are its inclusive spans."""
    mask = np.zeros(0x10000, bool)
    mask[[0, 1, 5, 0xFFFF]] = True
    assert F.runs(mask) == [[0, 1], [5, 5], [0xFFFF, 0xFFFF]]
    assert not F.runs(np.zeros(0x10000, bool))


def test_dependent_input_is_unproven():
    """A raster read steering a RAM store is refused, naming the input."""
    (state,), play, _ = _states(STEERED)
    with pytest.raises(F.Dependent, match="depends on input") as got:
        F.certify([state], play, VOLATILE)
    assert got.value.sites and isinstance(got.value, F.Unproven)


def test_no_cover_point_or_no_return_is_unproven():
    """A cover point past the limit, or a call past its cycles, is no certificate."""
    (state,), play, _ = _states(PLAYER)
    with pytest.raises(F.Unproven, match="no cover point within 2 calls"):
        F.certificate(state, play, VOLATILE, limit=2)
    with pytest.raises(F.Unproven, match="not certified"):
        F.certificate(state, play, VOLATILE, max_cycles=2)


def test_cell_values_as_fetched():
    """An address operand holds its start value and the table's entries; the immediate,
    outside the feed, takes every byte, proven by the closure."""
    image, play, cert, facts, syms = _patched()
    values, how, unproven = F.cell_values(image, play, cert, facts)
    assert values[syms["addr"]] == sorted({image[syms["addr"]], 4, 5, 6, 7})
    assert values[syms["imm"]] == list(range(256))
    assert (how, unproven) == ("closure", [])


def test_cell_values_unbounded_without_closure():
    """A closure that cannot close within its limit leaves the immediate unproven, the
    certificate's values kept."""
    image, play, cert, facts, syms = _patched()
    values, how, unproven = F.cell_values(image, play, cert, facts, limit=8)
    assert (how, unproven) == ("certificate", [syms["imm"]])
    assert image[syms["imm"]] in values[syms["imm"]]


def test_fetches_name_the_operand_kind():
    """The cells are the patched operand bytes alone, not the data play stores; a fetched
    operand byte of an absolute load forms an address, an immediate does not."""
    image, play, _, facts, syms = _patched()
    _, stored, code = F.footprint(facts, image)
    assert np.flatnonzero(code & stored).tolist() == [syms["addr"], syms["imm"]]
    a, v, operand = F.fetches(image, play, 2, code & stored)
    assert sorted(set(a.tolist())) == [syms["addr"], syms["imm"]]
    assert operand[a == syms["addr"]].all() and not operand[a == syms["imm"]].any()
    assert v[a == syms["imm"]].tolist() == [1, 2]
    none = F.fetches(image, play, 1, np.zeros(0x10000, bool))
    assert all(x.size == 0 for x in none)


def test_certify_records_cell_values():
    """With values, each state's record carries its cells' values and how they are proven,
    `cell_sets` joins them and ``cells`` holds them as tuples; without, there are none."""
    image, play, _, facts, syms = _patched()
    got = F.certify([image], play, VOLATILE, values=True)
    (rec,) = got.certificates
    assert rec["cells_by"] == "closure" and not rec["cells_open"]
    sets = F.cell_sets(got)
    assert sets[syms["imm"]] == list(range(256)) and set(sets) == {syms["addr"], syms["imm"]}
    assert got.cells == {a: tuple(v) for a, v in sets.items()}
    assert F.cell_sets(facts) is None
    open_ = {**rec, "cells_open": [f"{syms['imm']:04x}"]}
    assert F.cell_sets(F.Facts(certificates=(open_,))) is None


def test_open_cells_set_no_cells():
    """A state leaving a cell open sets no cell values, its record naming the cell."""
    image, play, _, _, syms = _patched()
    got = F.certify([image], play, VOLATILE, values=True, limit=8)
    assert got.cells is None and got.certificates[0]["cells_open"] == [f"{syms['imm']:04x}"]
    assert got.scratch is not None and got.slots is not None


def test_scratch_dead_at_entry():
    """A byte every call stores before loading is scratch; one some call loads first is
    live; one never stored is neither; a byte live in any state is not scratch."""
    image, play, cert, facts, syms = _patched(SCRATCH)
    dead, live = F.scratch(image, play, cert, facts, VOLATILE)
    assert dead == [syms["tmp"]] and set(live) == {syms["pos"], syms["half"]}
    got = F.certify([image], play, VOLATILE, values=True)
    assert F.scratch_set(got) == got.scratch == frozenset({syms["tmp"]})
    other = {"scratch": [f"{syms['half']:04x}"], "live": []}
    joined = dataclasses.replace(got, certificates=(*got.certificates, other))
    assert F.scratch_set(joined) == frozenset({syms["tmp"]})
    everywhere = ((0, 0x10000),)
    assert F.scratch(image, play, cert, facts, everywhere) == ([], [])


def test_slots_split_each_instructions_accesses():
    """Each access by its place in its instruction: a record's fields at one index set with
    bases a byte apart, a pointer's bytes apart from the read through it, its bases per song,
    a read-modify-write's load and store; proven by the certificate."""
    states, play, syms = _states(RECORDS, (0, 1))
    facts = F.certify(states, play, VOLATILE, values=True)
    rec, tab, at = syms["rec"], syms["tab"], play + 3
    assert all(r["slots_by"] == "certificate" and not r["slots_open"] for r in facts.certificates)
    slots, bases, at_per, per = F.slot_sets(facts)
    assert (facts.slots, facts.bases, facts.state_slots, facts.state_bases) == (
        slots,
        bases,
        at_per,
        per,
    )
    for f in range(3):
        q = (at + 6 * f, False, 0)
        assert slots[q] == {rec + f, rec + f + 3, rec + f + 6}
        assert bases[q] == {(rec + f, x) for x in (0, 3, 6)}
    ind = at + 21
    assert slots[(ind, False, 0)] == {0xFB} and slots[(ind, False, 1)] == {0xFC}
    assert slots[(ind, False, 2)] == {tab, tab + 1, tab + 2}
    assert bases[(ind, False, 2)] == {(tab + k, y) for k in (0, 1) for y in (0, 1)}
    assert (ind, False, 0) not in bases
    inc = ind + 5
    assert slots[(inc, False, 0)] == slots[(inc, True, 1)] == {syms["half"]}
    assert [p[(ind, False, 2)] for p in per] == [{(tab + k, 0), (tab + k, 1)} for k in (0, 1)]
    assert per[0][(at, False, 0)] == per[1][(at, False, 0)] == bases[(at, False, 0)]
    assert [a[(ind, False, 2)] for a in at_per] == [{tab, tab + 1}, {tab + 1, tab + 2}]


def test_slots_leave_split_failures_open():
    """A run of an instruction's accesses no count splits, or of an opcode play may store,
    is left open; a slot that does not join to the certified accesses opens its instruction.
    """
    mem = np.zeros(0x10000, np.uint8)
    mem[0x1000] = 0xAD  # lda abs: one access
    log = np.array([0x1000 << 17 | 0x20, 0x1000 << 17 | 0x21], np.int64)
    keys, pairs, bad = F.split_log(log[:1], log[:1] & 0xFFFF, mem)
    assert bad == [] and keys.size == 1 and pairs.size == 0
    mem[0x1000] = 0xB1  # lda (zp),y: three accesses
    assert F.split_log(log, log & 0xFFFF, mem)[2] == [0x1000]
    empty = np.zeros(0, np.int64)
    keys, pairs, bad = F.split_log(empty, empty, mem)
    assert (keys.size, pairs.size, bad) == (0, 0, [])
    got = {(0x1000, False, 0): frozenset({0x20})}
    assert F.differ(got, {(0x1000, False): frozenset({0x21})}, []) == {0x1000}
    assert not F.differ(got, {(0x1000, False): frozenset({0x21})}, [0x1000])


def test_slots_of_a_stored_opcode_are_open():
    """An instruction whose opcode byte play may store has no slots, only its place open."""
    image, play, cert, _, _ = _patched()
    stored = np.zeros(0x10000, bool)
    stored[play] = True
    got, pairs, open_ = F.slots(image, play, int(cert.calls), stored)
    assert open_ == [play] and all(q[0] != play for q in (*got, *pairs))
    assert F.slots(image, play, 0, stored) == ({}, {}, [])


def test_slot_values_fall_back_to_the_closure(monkeypatch):
    """Slots that do not join to the certified accesses over the certificate's calls are
    taken over the closure's; where it does not close, their instruction is left open.
    """
    image, play, cert, facts, _ = _patched()
    full = F.slots(image, play, int(cert.calls), np.zeros(0x10000, bool))
    short = ({q: v for q, v in full[0].items() if q[0] != play}, full[1], [])
    monkeypatch.setattr(
        F, "slots", lambda _i, _p, calls, _s, **_k: full if calls > cert.calls else short
    )
    assert F.slot_values(image, play, cert, facts)[2:] == ("closure", [])
    got, _, how, left = F.slot_values(image, play, cert, facts, limit=8)
    assert (how, left) == ("certificate", [play])
    assert all(q[0] != play for q in got)


def test_slot_order_is_stable_across_runs_and_states():
    """Each site's places are the same in every run and every start state: the per-store
    order of an instruction's accesses does not depend on the state or the replay."""
    states, play, _ = _states(RECORDS, (0, 1))

    def places():
        facts = F.certify(states, play, VOLATILE, values=True)
        out = []
        for d in facts.state_slots:
            got = {}
            for q, st, i in d:
                got.setdefault((q, st), set()).add(i)
            out.append(got)
        return out

    one, two = places(), places()
    assert one == two and one[0] == one[1]
    assert any(len(v) > 1 for v in one[0].values())


def test_states_in_order_with_repeats():
    """Each state's own accesses, its pointer's bytes and the bytes through it, follow `states`'
    order, a repeated state certified once."""
    states, play, syms = _states(RECORDS, (1, 0, 1))
    facts = F.certify(states, play, VOLATILE)
    ind = play + 24
    tab, ptr = syms["tab"], {0xFB, 0xFC}
    assert [s[(ind, False)] for s in facts.states] == [
        ptr | {tab + k, tab + k + 1} for k in (1, 0, 1)
    ]
    assert facts.certificates[0] == facts.certificates[2]
    assert facts.accesses[(ind, False)] == ptr | {tab + k for k in range(3)}
