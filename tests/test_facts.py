"""jennings.coverage.facts: run facts of an entry from its start states, proven by the whole
state's repeat or a certificate."""

import dataclasses
import random
import types

import numpy as np
import pytest

import facts_reference as FR
import helpers as H
from test_memo import _soup
from jennings.coverage import certificate as V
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
    lda $b012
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
    sta $b400
    lda rec+1,x
    sta $b401
    lda rec+2,x
    sta $b402
    ldy half
    lda ($fb),y
    sta $b403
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
VOLATILE = ((0xB000, 0xC000),)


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
    facts = F.certify([state], play, VOLATILE, memo_limit=0)
    tab = syms["tab"]
    assert play in facts.executed and facts.proven == {play: "certificate"}
    assert facts.accesses[(play + 3, False)] == set(range(tab, tab + 4))
    assert facts.accesses[(play + 6, True)] == {syms["out"]}
    assert facts.states == (facts.accesses,) and facts.assumed == F.ASSUMED
    assert (play, play + 3) in facts.edges
    assert F.runs(F.song_data(facts, state)) == [[tab, tab + 3]]
    assert all(getattr(facts, n) is None for n in ("cells", "scratch", *F.SLOTS))
    (rec,) = facts.certificates
    assert rec["ok"] and rec["calls"] >= 4 and "cells" not in rec and rec["how"] == "certificate"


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
        F.certify([state], play, VOLATILE, inputs=VOLATILE)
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
    got = F.certify([image], play, VOLATILE, values=True, limit=8, memo_limit=0)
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
    facts = F.certify(states, play, VOLATILE, values=True, memo_limit=0)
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
    keys, pairs, bad = FR.split_log(log[:1], log[:1] & 0xFFFF, mem)
    assert bad == [] and keys.size == 1 and pairs.size == 0
    mem[0x1000] = 0xB1  # lda (zp),y: three accesses
    assert FR.split_log(log, log & 0xFFFF, mem)[2] == [0x1000]
    empty = np.zeros(0, np.int64)
    keys, pairs, bad = FR.split_log(empty, empty, mem)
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


@pytest.mark.parametrize("seed", range(40))
def test_batched_calls_fetch_the_latest_earlier_write_of_each_cell(seed):
    """Random calls fetching a few addresses, some no cell, under writes at indices before,
    within and past each call's, repeated at one index and address: the numpy reference's
    fetches, in order, and the cells left are the call by call reference's."""
    rng = np.random.default_rng(seed)
    pool = rng.choice(np.arange(3, 0x10000), 6, replace=False)
    mask = np.zeros(0x10000, bool)
    mask[pool[:4]] = True
    held = rng.integers(0, 256, 0x10000).astype(np.uint8)
    step = int(rng.integers(0, 1 << 40))
    traces, starts, writes, per = [], [], [], []
    for _ in range(int(rng.integers(1, 8))):
        pcs = rng.choice(np.r_[pool, pool - 1, pool - 2, rng.integers(0, 0x10000, 2)], 30)
        n = int(rng.integers(0, 12))
        mine = np.stack(
            [
                step + rng.integers(-3, pcs.size + 3, n),
                rng.choice(pool[: 4 + seed % 3], n),
                rng.integers(0, 256, n),
            ],
            axis=1,
        ).tolist()
        if seed % 2:
            mine.sort(key=lambda r: r[0])
        traces.append(pcs.astype(np.int64))
        starts.append((step, len(writes)))
        per.append((step, mine))
        writes += mine
        step += pcs.size + int(rng.integers(0, 3))
    got, want = ([], [], []), ([], [], [])
    left, start = held.copy(), held.copy()
    FR.calls_batched(traces, np.array(starts, np.int64), left, mask, writes, got)
    for pcs, (base, mine) in zip(traces, per):
        FR.call_per_write(pcs, base, held, mask, mine, want)
    assert np.array_equal(left, held)
    for g, w in zip(_joined(got), _joined(want)):
        assert np.array_equal(g, w)
    assert not writes or not np.array_equal(left, start)


def _joined(out):
    """Each of `out`'s three lists of arrays as one array."""
    return [np.concatenate(x) if x else np.zeros(0, np.int64) for x in out]


def _routine(seed):
    """(image, cells) of a random routine that stores into its own operands from the start."""
    ram, syms = H.image("    inc imm0+1\n    sta imm1+1\n" + _soup(random.Random(seed)))
    mask = np.zeros(0x10000, bool)
    mask[0x1000 : syms["c0"]] = True
    return ram, mask


def _same(got, want):
    """Whether arrays `got` and `want` are equal, dtypes included."""
    return all(g.dtype == w.dtype and np.array_equal(g, w) for g, w in zip(got, want))


@pytest.mark.parametrize("seed", range(24))
def test_fetches_equal_the_references_on_self_modifying_routines(seed, monkeypatch):
    """Random routines storing into their own operands and opcodes, every byte of them a cell:
    each native fetch's address, value and kind, in order, as the call by call reference and
    the numpy reference in batches of any size give them, some value patched."""
    ram, mask = _routine(seed)
    calls = 12 + seed * 40
    want = FR.fetches_per_call(ram, 0x1000, calls, mask)
    assert want[0].size and (want[1] != np.asarray(ram, np.uint8)[want[0]]).any()
    assert _same(F.fetches(ram, 0x1000, calls, mask), want)
    for batch in (FR.BATCH, 1, 1 + seed * 13):
        monkeypatch.setattr(FR, "BATCH", batch)
        assert _same(FR.fetches(ram, 0x1000, calls, mask), want)


def test_fetches_equal_the_references_on_an_incremented_immediate():
    """A read-modify-write of an immediate, written twice in its instruction, fetched later
    as the value it left, over more calls than one native chunk."""
    image, play, _, facts, _ = _patched()
    _, stored, code = F.footprint(facts, image)
    calls = C.CHUNK + 40
    want = FR.fetches_per_call(image, play, calls, code & stored)
    assert len(set(want[1].tolist())) > 8
    assert _same(F.fetches(image, play, calls, code & stored), want)
    assert _same(FR.fetches(image, play, calls, code & stored), want)


def test_fetches_see_a_write_of_the_return_address_from_the_second_instruction():
    """An operand on the stack page that the pushed return address overwrites is fetched by
    the call's first instruction as it was, as the references do; the calls go on through a
    BRK and its RTI to the RTS."""
    ram = np.zeros(0x10000, np.uint8)
    ram[0x1FD:0x202] = [0xA9, 0x55, 0x00, 0xEA, 0x60]  # lda #$55; brk; rts
    ram[[0xFFFE, 0xFFFF, 0x1000]] = [0x00, 0x10, 0x40]  # irq -> rti
    mask = np.zeros(0x10000, bool)
    mask[0x1F0:0x210] = True
    want = FR.fetches_per_call(ram.tobytes(), 0x1FD, 2, mask, max_cycles=2000)
    assert want[1][want[0] == 0x1FE][0] == 0x55
    assert _same(F.fetches(ram.tobytes(), 0x1FD, 2, mask, max_cycles=2000), want)


def _stored(seed):
    """(image, cells, stored, calls) of :func:`_routine` `seed`, some of its bytes stored."""
    ram, mask = _routine(seed)
    stored = np.zeros(0x10000, bool)
    stored[np.flatnonzero(mask)[:: 3 + seed % 5]] = True
    return ram, mask, stored, 12 + seed * 40


@pytest.mark.parametrize("seed", range(24))
def test_slots_equal_the_reference_on_random_routines(seed):
    """Random routines' slots, pairs and open instructions, natively placed, as the numpy
    split of each call's log gives them, some opcode stored."""
    ram, mask, stored, calls = _stored(seed)
    got = F.slots(ram, 0x1000, calls, stored)
    assert got == FR.slots(ram, 0x1000, calls, stored) and got[0] and got[2]


def test_slots_equal_the_reference_through_pointers():
    """Indexed records and a ``(zp),Y`` pointer per song, over more calls than one chunk, the
    keys from each class's first call, also where the census was run on past the calls."""
    states, play, _ = _states(RECORDS, songs=(0, 1))
    for state in states:
        want = FR.slots(state, play, C.CHUNK + 9, np.zeros(0x10000, bool))
        ran = C.Calls(state, play, max_cycles=F.MAX_CYCLES).run(C.CHUNK + 40)
        for kw in ({}, {"ran": ran}):
            got = F.slots(state, play, C.CHUNK + 9, np.zeros(0x10000, bool), **kw)
            assert got == want and got[1]


#: Play indexing page zero past its end: ``zp,X`` and ``zp,Y`` wrap within the page.
WRAPPING = """
play:
    inc pos
    ldx pos
    lda $f0,x
    sta out
    ldy pos
    ldx $f8,y
    stx out
    rts
pos !byte $0c
out !byte 0
"""


def test_slots_equal_the_reference_where_page_zero_wraps():
    """Each page-zero indexed access pairs its operand with an index wrapped in the page."""
    ram, syms = H.image(WRAPPING)
    got = F.slots(ram, syms["play"], 300, np.zeros(0x10000, bool))
    assert got == FR.slots(ram, syms["play"], 300, np.zeros(0x10000, bool))
    (pairs,) = [v for (q, _, _), v in got[1].items() if q == syms["play"] + 6]
    assert (0xF0, 0x12) in pairs and max(i for _, i in pairs) == 0xFF


#: Facts loading and storing every byte, so every byte outside the excluded ranges is a
#: candidate for scratch.
EVERY = F.Facts({(0, False): frozenset(range(0x10000)), (0, True): frozenset(range(0x10000))})


@pytest.mark.parametrize("seed", range(16))
def test_scratch_by_class_equals_scratch_call_by_call(seed):
    """Each class's first call, restored, gives every call's dead and live bytes, on random
    routines storing into their own operands; a census already run on past the calls asked
    counts only the classes of those calls."""
    ram, _ = _routine(seed)
    calls = 12 + seed * 40
    cand = F.footprint(EVERY, ram)[0] & F.footprint(EVERY, ram)[1]
    cand[0x100:0x200] = False
    want = FR.scratch(ram, 0x1000, calls, cand)
    cert = types.SimpleNamespace(calls=calls)
    assert F.scratch(ram, 0x1000, cert, EVERY) == want
    ran = C.Calls(ram, 0x1000, max_cycles=F.MAX_CYCLES).run(3 * calls)
    assert F.scratch(ram, 0x1000, cert, EVERY, calls=ran) == want
    cen, n = F.census(ran, calls)
    assert n == len({cen.class_of(k) for k in range(calls)})


def _census(cen):
    """What a census holds of its calls: each call's class, each class's first call, the
    first sightings and the columns."""
    classes = [cen.class_of(k) for k in range(cen.calls)]
    return classes, [cen.first(c) for c in range(cen.classes)], cen.firsts(), cen.columns()


@pytest.mark.parametrize("seed", range(16))
def test_one_pass_equals_the_separate_replays(seed):
    """On random routines storing into their own operands and opcodes, one pass gives each
    cell's values and openness, the slots and pairs, and the census, as the fetches' replay,
    the pairs' replay and the census run alone give them, with and without a feed."""
    ram, mask, stored, calls = _stored(seed)
    ran = C.Calls(ram, 0x1000, max_cycles=F.MAX_CYCLES)
    got = F.valued(ram, 0x1000, calls, mask, ran=ran)
    alone = C.Calls(ram, 0x1000, max_cycles=F.MAX_CYCLES).run(calls)
    assert got.calls == ran.calls == calls and _census(ran.census) == _census(alone.census)
    feed = np.flatnonzero(mask)[::2].tolist()
    for fed in ((), feed):
        want = FR.values_separately(ram, 0x1000, calls, mask, fed)
        assert F._cells(got, ram, mask, fed) == want
    assert want[1] and any(len(v) > 1 for v in want[0].values())
    want = FR.slots_separately(ram, 0x1000, calls, stored, ran=alone)
    assert F.slots(ram, 0x1000, calls, stored, ran=ran, pairs=got) == want and want[0]


def test_one_pass_runs_alone_beside_a_census_already_run():
    """A census that has already run is not run along; the pass gives what it gives alone."""
    ram, mask = _routine(3)
    ran = C.Calls(ram, 0x1000, max_cycles=F.MAX_CYCLES).run(40)
    before = _census(ran.census)
    got = F.valued(ram, 0x1000, 90, mask, ran=ran)
    assert _census(ran.census) == before and got.calls == 90
    assert F._cells(got, ram, mask, ()) == FR.values_separately(ram, 0x1000, 90, mask, ())


def test_one_pass_with_a_census_whose_call_does_not_return_is_unproven():
    """A call that does not return ends the pass and the census run along, and the stages
    over its classes refuse."""
    ram, syms = H.image("play:\n    jmp play\n")
    ran = C.Calls(ram, syms["play"], max_cycles=1000)
    got = F.valued(ram, syms["play"], 4, np.zeros(0x10000, bool), max_cycles=1000, ran=ran)
    assert got.calls == ran.calls == 1 and ran.failed is not None
    with pytest.raises(F.Unproven, match="does not return"):
        F.classes(ram, syms["play"], 4, 1000, ran)


def test_cells_and_slots_share_one_closure_and_one_pass_per_count(monkeypatch):
    """The value stages of a certificate run its closure once and one pass per number of
    calls, and give what they give each on its own."""
    image, play, cert, facts, _ = _patched()
    alone = (F.cell_values(image, play, cert, facts), F.slot_values(image, play, cert, facts))
    closures, passes = [], []
    real_closure, real_valued = V.closure, F.valued

    def closure(*a, **k):
        closures.append(1)
        return real_closure(*a, **k)

    def valued(image, pc, calls, *a, **k):
        passes.append((calls, k.get("pairs", True)))
        return real_valued(image, pc, calls, *a, **k)

    monkeypatch.setattr(V, "closure", closure)
    monkeypatch.setattr(F, "valued", valued)
    shared = F.Passes(image, play, cert, facts)
    got = (
        F.cell_values(image, play, cert, facts, passes=shared),
        F.slot_values(image, play, cert, facts, passes=shared),
    )
    assert got == alone and alone[0][1] == "closure"
    assert len(closures) == 1 and len(passes) == 2 and passes[0] == (cert.calls, True)
    assert passes[1][0] > cert.calls and not passes[1][1] and alone[1][2] == "certificate"
    both = F.Passes(image, play, cert, facts)
    cells_only, full = both.valued(9, pairs=False), both.valued(9)
    assert both.open_cells() and full is not cells_only and both.valued(9, cells=False) is full
    assert both.valued(9, pairs=False) is cells_only and not cells_only.pairs()[0]
    values, open_ = FR.values_separately(image, play, int(cert.calls), shared.mask, cert.feed)
    assert open_ and alone[0][0] != values


def test_class_replays_of_a_census_that_fails_are_unproven():
    """A census whose calls do not return gives no classes, and the stages refuse."""
    ram, syms = H.image("play:\n    jmp play\n")
    ran = C.Calls(ram, syms["play"], max_cycles=1000)
    assert F.census(ran, 4) == (None, 0)
    with pytest.raises(F.Unproven, match="does not return"):
        F.classes(ram, syms["play"], 4, 1000)


#: The Facts fields both routes must agree on.
SAME = [f.name for f in dataclasses.fields(F.Facts) if f.name not in ("certificates", "proven")]


@pytest.mark.parametrize("name", ["PLAYER", "PATCHER", "SCRATCH", "RECORDS", "WRAPPING"])
def test_the_whole_state_repeat_proves_what_the_certificate_does(name):
    """Where the whole state repeats within the memo's limit, its calls prove every fact the
    certificate route does, each state's record a closure's."""
    src = globals()[name]
    if "init:" in src:
        states, play, _ = _states(src, (0, 1))
    else:
        ram, syms = H.image(src)
        states, play = [bytes(ram)], syms["play"]
    shut = F.certify(states, play, VOLATILE, values=True)
    cert = F.certify(states, play, VOLATILE, values=True, memo_limit=0)
    assert all(getattr(shut, n) == getattr(cert, n) for n in SAME)
    assert shut.proven == {play: "closure"} and cert.proven == {play: "certificate"}
    for rec, other in zip(shut.certificates, cert.certificates):
        assert rec["how"] == "closure" and rec["ok"] and rec["reads"] == []
        assert rec["calls"] >= 1 and "feed" not in rec and other["how"] == "certificate"
        assert rec["cells_by"] == rec["slots_by"] == "closure"
    closed = F.closure(states[0], play, VOLATILE)
    assert closed.accesses == shut.states[0] and set(closed.edges) <= shut.edges


def test_states_that_do_not_repeat_take_the_certificate_route(monkeypatch):
    """A state whose whole state does not repeat in time, or that loads a volatile address, is
    certified; facts of both kinds of state say so."""
    states, play, _ = _states(RECORDS, (0, 1))
    assert F.closure(states[0], play, VOLATILE, limit=1) is None
    assert F.closure(states[0], play, ((0, 0x10000),)) is None
    whole = F.closure

    def first_only(image, *a, **k):
        return whole(image, *a, **k) if image == states[0] else None

    monkeypatch.setattr(F, "closure", first_only)
    monkeypatch.setattr(F, "flowed", lambda *a, **k: None)
    got = F.certify(states, play, VOLATILE, values=True)
    assert got.proven == {play: "certificate+closure"}
    assert [r["how"] for r in got.certificates] == ["closure", "certificate"]


def test_parallel_states_equal_the_states_one_after_another():
    """Facts of several states, repeated and out of order, on several threads equal those of
    one thread, records and order included, by closure and by certificate."""
    states, play, _ = _states(RECORDS, (0, 1, 2))
    mixed = [states[1], states[0], states[1], states[2]]
    for memo_limit in (F.MEMO_LIMIT, 0):
        kw = {"values": True, "memo_limit": memo_limit}
        one = F.certify(mixed, play, VOLATILE, workers=1, **kw)
        many = F.certify(mixed, play, VOLATILE, workers=4, **kw)
        assert one == many and len(set(one.certificates[0]["slots"])) > 1
        assert one.states[0] == one.states[2] != one.states[1]


def test_each_raises_the_first_refusal_in_order():
    """Of several items that raise, the first in order raises, whichever finishes first; the
    rest are given in order."""
    import threading  # pylint: disable=import-outside-toplevel

    late = threading.Event()

    def prove(k):
        if k == 1:
            late.wait(5)
            raise F.Unproven("one")
        if k == 3:
            late.set()
            raise F.Unproven("three")
        return k * k

    with pytest.raises(F.Unproven, match="one"):
        F.each(prove, [0, 1, 2, 3], workers=4)
    assert F.each(lambda k: k * k, [3, 1, 2], workers=2) == [9, 1, 4]
    assert F.each(lambda k: k + 1, [3, 1], workers=1) == [4, 2]


def test_a_refusal_stops_the_drives_of_the_states_after_it():
    """Where a state is refused, the states after it that are still running have their native
    drives stopped and the refusal is raised without waiting for them to end."""
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel

    ram, syms = H.image("play:\n    jmp play\n")
    started, ends = threading.Event(), []

    def prove(k):
        if k == 0:
            started.wait(5)
            raise F.Unproven("first")
        m = C.machine(ram)
        started.set()
        t = time.perf_counter()
        ends.append((m.run_to_rts(syms["play"], 0, 1 << 40), time.perf_counter() - t))
        return k

    t = time.perf_counter()
    with pytest.raises(F.Unproven, match="first"):
        F.each(prove, [0, 1], workers=2)
    assert time.perf_counter() - t < 30 and len(ends) == 1 and ends[0][1] < 30
    scope = F.Cancel()
    assert not scope.cancelled
    scope.cancel()
    assert scope.cancelled
