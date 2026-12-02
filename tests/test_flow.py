"""jennings.memo.flow: every access and edge of a routine, against the brute-force orbit."""

import importlib
import random

import pytest

from helpers import COUNTERS, image
from jennings import kept, memo
from jennings.memory import NATIVE
from test_memo import MAX_CYCLES, PLAY, RAM, _soup, brute_force, machine

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

#: The whole state of :data:`RAM`'s memory and the registers carried between calls.
WHOLE = memo.state_cells(**RAM)


def proven(ram, limit, **kw):
    """:func:`memo.flow` of ``ram`` past the memo-first calls, after asserting its sets are the
    brute-force orbit's where that closes, and hold them where it stays open."""
    (end, _, accesses, edges), _ = brute_force(ram, limit, cells=WHOLE, volatile=RAM["volatile"])
    got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, limit, quick=0, **RAM, **kw)
    sets = list(got[2]), list(got[3])
    if end == "closed" or got[4]["route"] == "fallback":
        assert sets == (accesses, edges), got[4]
    else:
        assert set(accesses) <= set(sets[0]) and set(edges) <= set(sets[1]), got[4]
    return got


def stored(got, addr):
    """Whether the orbit ``got`` holds a store to ``addr``."""
    return any(int(k) & 0x1FFFF == 1 << 16 | addr for k in got[2])


def test_counters_close_by_the_cells_their_events_depend_on():
    ram, _ = image(COUNTERS)
    got = proven(ram, 1000)
    assert got[4]["route"] == "fed" and got[4]["period"] == 15


def test_a_counter_nothing_branches_on_is_left_out():
    ram, _ = image(COUNTERS.replace("+   rts", "+   inc w\n    rts") + "w !byte 0\n")
    got = proven(ram, 1 << 17)
    assert got[4]["route"] == "fed" and got[4]["period"] == 15


def test_a_counter_compared_late_is_kept_however_late():
    src = """
    inc w
    bne +
    inc w+1
+   lda w+1
    cmp #200
    bne +
    lda #3
    sta k
    sta hit
+   inc k
    lda k
    and #7
    sta k
    rts
w   !word 0
k   !byte 0
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 17)
    assert got[4]["route"] == "fed"
    assert stored(got, s["hit"])


def test_state_carried_in_stack_bytes_is_state():
    src = """
    tsx
    lda $0100-2,x
    clc
    adc #1
    sta $0100-2,x
    cmp #50
    bne +
    sta hit
+   rts
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 12)
    assert stored(got, s["hit"])


def test_an_operand_written_by_the_routine_is_state():
    src = """
imm lda #0
    clc
    adc #1
    sta imm+1
    cmp #90
    bne +
    sta hit
+   rts
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 12)
    assert stored(got, s["hit"])


def test_a_register_carried_between_calls_is_state():
    src = """
    inx
    cpx #77
    bne +
    stx hit
+   rts
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 12)
    assert stored(got, s["hit"])


def test_a_volatile_load_falls_back_to_the_memo():
    ram, _ = image("    lda $d012\n    inc c\n    rts\nc !byte 0")
    got = proven(ram, 100)
    assert (got[0], got[4]["route"]) == ("volatile", "fallback")


def test_what_the_memo_closes_first_is_its_result():
    ram, _ = image(COUNTERS)
    got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 1000, **RAM)
    assert (got[0], got[1], got[4]["route"]) == ("closed", 16, "memo-first")


@pytest.mark.parametrize("seed", range(400))
def test_random_routines_take_every_access_and_edge_of_the_orbit(seed):
    ram, _ = image(_soup(random.Random(seed)))
    proven(ram, 1 << 13)


def test_an_opcode_written_by_the_routine_is_state():
    src = """
    lda c
    eor #1
    sta c
    asl
    eor #$e8
    sta op
op  nop
    cpx #77
    bne +
    stx hit
+   rts
c   !byte 0
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 12)
    assert stored(got, s["hit"])


def test_a_store_a_branch_skips_is_a_dependence_of_what_it_stores_to():
    src = """
    inc c
    lda c
    cmp #40
    bne +
    lda #0
    sta c
    inc k
+   lda k
    cmp #3
    bne +
    sta hit
+   rts
c   !byte 0
k   !byte 0
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 12)
    assert stored(got, s["hit"])


def test_a_call_that_runs_out_of_cycles_late_ends_the_orbit_as_the_memo_ends_it():
    src = """
    inc c
    ldy c
-   ldx #0
--  dex
    bne --
    dey
    bne -
    rts
c   !byte 0
"""
    ram, _ = image(src)
    got = proven(ram, 1 << 12)
    assert got[4]["route"] == "fallback"


def test_variables_in_the_stack_page_are_state():
    src = """
    inc $0178
    lda $0178
    cmp #60
    bne +
    lda #0
    sta $0178
    inc $0179
+   lda $0179
    cmp #5
    bne +
    sta hit
+   rts
hit !byte 0
"""
    ram, s = image(src)
    got = proven(ram, 1 << 15)
    assert got[4]["route"] == "fed" and got[4]["period"] == 256 * 60 and stored(got, s["hit"])


def test_calls_with_no_state_their_events_depend_on_are_one_call():
    ram, _ = image("    lda #3\n    sta out\n    inc n\n    rts\nout !byte 0\nn !byte 0")
    got = proven(ram, 1 << 12)
    assert got[4]["route"] == "fed" and got[4]["fed"] == 0


def kept_route(src, limit, learn=1 << 10, route="kept"):
    """:func:`proven` of ``src`` learning from ``learn`` calls, which must take ``route``."""
    ram, s = image(src)
    got = proven(ram, limit, learn=learn)
    assert got[4]["route"] == route, got[4]
    return got, s


def test_counters_nothing_else_reads_are_followed_past_the_calls_learned():
    src = """
    inc a
    lda a
    cmp #61
    bne +
    lda #0
    sta a
+   cmp #7
    bne +
    sta ha
+   inc b
    lda b
    cmp #47
    bne +
    lda #0
    sta b
+   cmp #9
    bne +
    sta hb
+   rts
a  !byte 0
b  !byte 0
ha !byte 0
hb !byte 0
"""
    got, s = kept_route(src, 1 << 13)
    assert got[4]["units"] == 2 and stored(got, s["ha"]) and stored(got, s["hb"])


def test_an_access_a_left_out_counter_gates_is_met_with_every_kept_value():
    src = """
    inc k
    lda k
    cmp #7
    bne +
    lda #0
    sta k
+   lda k
    sta j
    inc u
    lda u
    cmp #200
    bne +
    lda #0
    sta u
+   cmp #150
    bne +
    ldx k
    sta tab,x
+   rts
k   !byte 0
j   !byte 0
u   !byte 0
tab !fill 8, 0
"""
    kept_route(src, 1 << 12, learn=1 << 8)


def _counters(rng):
    """A routine of two to four counters of random lengths, each storing where it meets a
    random value, one indexing a table by a kept counter, and a register carried out."""
    names = [f"c{i}" for i in range(rng.randint(2, 4))]
    body, data = [
        "    inc k",
        "    lda k",
        "    cmp #5",
        "    bne +",
        "    lda #0",
        "    sta k",
        "+   ldx k",
    ], []
    for name in names:
        length, hit = rng.randint(3, 90), rng.randint(0, 2)
        body += [
            f"    inc {name}",
            f"    lda {name}",
            f"    cmp #{length}",
            "    bne +",
            "    lda #0",
            f"    sta {name}",
            f"+   cmp #{hit}",
            "    bne +",
            f"    sta h{name},x" if rng.random() < 0.5 else f"    sta h{name}",
        ]
        body.append("+   nop")
        data += [f"{name} !byte {rng.randint(0, 2)}", f"h{name} !fill 6, 0"]
    return "\n".join(body + ["    rts", "k !byte 0"] + data) + "\n"


@pytest.mark.parametrize("seed", range(60))
def test_the_native_follower_is_the_python_one(seed, monkeypatch):
    ram, _ = image(_counters(random.Random(seed)))
    got = proven(ram, 1 << 15, learn=1 << 6)
    if got[4]["route"] != "kept":
        return
    follow = kept.kept_orbit
    monkeypatch.setattr(kept, "kept_orbit", lambda *a, **k: follow(*a, **k, engine="python"))
    _same(got, proven(ram, 1 << 15, learn=1 << 6))


def _same(got, again):
    """Assert two proofs have the same stats, accesses and edges."""
    assert again[4] == got[4]
    assert list(again[2]) == list(got[2]) and list(again[3]) == list(got[3])


def _gated(rng):
    """A routine whose access, gated by a left-out counter of a random prime length, is indexed
    by a kept counter of a shorter one, so its situations outrun the calls learned from."""
    k, u, hit = rng.randint(7, 13), rng.choice((163, 179, 191, 211, 233, 251)), rng.randint(0, 150)
    return f"""
    inc k
    lda k
    cmp #{k}
    bne +
    lda #0
    sta k
+   inc u
    lda u
    cmp #{u}
    bne +
    lda #0
    sta u
+   cmp #{hit}
    bne +
    ldx k
    sta tab,x
    inc w
+   rts
k   !byte 0
u   !byte 0
w   !byte 0
tab !fill 16, 0
"""


@pytest.mark.parametrize("seed", range(8))
def test_situations_run_through_the_memo_are_those_run_alone(seed, monkeypatch):
    ram, _ = image(_gated(random.Random(seed)))
    got = proven(ram, 1 << 16, learn=1 << 10)
    assert got[4]["route"] == "kept" and got[4]["runs"] > 0, got[4]
    real = kept._core()

    class Alone:  # pylint: disable=too-few-public-methods
        """The native core with each situation run alone."""

        @staticmethod
        def follow_units(*args):
            """``follow_units`` without the memo."""
            return real.follow_units(*args, memo=False)

    monkeypatch.setattr(kept, "_core", lambda: Alone)
    _same(got, proven(ram, 1 << 16, learn=1 << 10))


#: A 16-bit counter whose high byte reaches 200 only after the calls learned, a counter ``k``
#: it then resets, and a 24-bit counter ``v`` nothing branches on that keeps the whole state
#: from repeating within the limit.
LATE = """
    inc w
    bne +
    inc w+1
+   lda w+1
    cmp #200
    bne +
    lda #3
    sta k
    sta hit
+   inc k
    lda k
    and #7
    sta k
    inc v
    bne +
    inc v+1
    bne +
    inc v+2
+   rts
w   !word 0
k   !byte 0
hit !byte 0
v   !fill 3, 0
"""


def far_route(src, limit, cells, learn=1 << 10):
    """:func:`proven` of ``src`` by the fed cells' repeat past ``learn`` calls, its sets
    those of the brute-force orbit over ``cells`` alone (symbols, ``+`` an offset), which
    must close."""
    got, s = kept_route(src, limit, learn, "fed-far")
    ram = image(src)[0]
    over = [s[c.split("+")[0]] + int(c.partition("+")[2] or 0) for c in cells]
    (end, _, accesses, edges), _ = brute_force(ram, limit, cells=over, volatile=RAM["volatile"])
    assert end == "closed" and (list(got[2]), list(got[3])) == (accesses, edges)
    return got, s


def test_fed_cells_repeating_past_the_calls_learned_close_without_the_rest():
    got, s = far_route(LATE, 1 << 18, ["w", "w+1", "k"])
    whole = brute_force(image(LATE)[0], 1 << 18, cells=WHOLE, volatile=RAM["volatile"])[0]
    assert whole[0] == "open" and stored(got, s["hit"])
    assert got[4]["learned"] > 1 << 10


def test_a_cell_first_branched_on_past_the_calls_learned_is_learned_into_the_fed_cells():
    src = """
    inc w
    bne +
    inc w+1
+   lda w+1
    cmp #200
    bne skip
    lda w
    bne skip
    ldx z
    sta tab,x
skip
    inc z
    lda z
    cmp #3
    bne +
    lda #0
    sta z
+   inc v
    bne +
    inc v+1
    bne +
    inc v+2
+   rts
w   !word 0
z   !byte 0
v   !fill 3, 0
tab !fill 3, 0
"""
    got, s = far_route(src, 1 << 18, ["w", "w+1", "z"])
    assert all(stored(got, s["tab"] + i) for i in range(3)) and got[4]["learned"] == 3 << 16


def test_fed_cells_that_do_not_repeat_within_the_limit_fall_back_to_the_memo():
    src = LATE.replace("cmp #200", "cmp v+2")
    got = proven(image(src)[0], 1 << 16, learn=1 << 10)
    assert got[4]["route"] == "fallback" and got[0] == "open"


#: Two counters of coprime periods gating a third, followed past the calls learned.
KEPT_FAR = """
    inc a
    lda a
    cmp #31
    bne +
    lda #0
    sta a
+   inc b
    lda b
    cmp #37
    bne +
    lda #0
    sta b
+   lda a
    ora b
    bne +
    inc u
+   ldx u
    sta tab,x
    rts
a   !byte 0
b   !byte 0
u   !byte 0
tab !fill 256, 0
"""


def test_kept_cells_repeating_past_the_calls_learned_are_followed_from_their_repeat():
    src = KEPT_FAR
    ram, s = image(src)
    got = proven(ram, 1 << 18, learn=1 << 10)
    assert got[4]["route"] == "kept-far" and got[4]["learned"] == 31 * 37, got[4]
    over = [s["a"], s["b"], s["u"]]
    (end, _, accesses, edges), _ = brute_force(ram, 1 << 20, cells=over, volatile=RAM["volatile"])
    assert end == "closed" and (list(got[2]), list(got[3])) == (accesses, edges)
    assert all(stored(got, s["tab"] + i) for i in range(256))


def counted(monkeypatch):
    """Lists of the calls each learning, trajectory and fresh census ran over during a flow."""
    C = importlib.import_module("jennings.coverage.components")
    seen = {"learn": [], "trajectory": [], "census": []}

    def noting(name, f, at):
        def noted(*args, **kw):
            seen[name].append(args[at])
            return f(*args, **kw)

        return noted

    monkeypatch.setattr(C, "learn", noting("learn", C.learn, 2))
    monkeypatch.setattr(C, "trajectory", noting("trajectory", C.trajectory, 3))
    monkeypatch.setattr(C.Calls, "__init__", noting("census", C.Calls.__init__, 0))
    return seen


def test_far_routes_learn_each_call_count_once_and_reuse_its_census(monkeypatch):
    """The far routes take the components learned over the first calls on, and the events of
    the fed calls and the trajectory of known fed cells from the census learned on."""
    seen = counted(monkeypatch)
    got = far_route(LATE, 1 << 18, ["w", "w+1", "k"])[0]
    assert got[4]["route"] == "fed-far" and len(seen["learn"]) == len(set(seen["learn"]))
    assert len(seen["census"]) == len(seen["learn"])
    for k in seen:
        seen[k].clear()
    ram = image(KEPT_FAR)[0]
    got = memo.flow(machine(ram), PLAY, 0, MAX_CYCLES, 1 << 18, quick=0, learn=1 << 10, **RAM)
    assert got[4]["route"] == "kept-far" and seen["learn"] == [1 << 10, 31 * 37]
    assert len(seen["census"]) == 2


def test_fed_cells_the_census_records_need_no_trajectory(monkeypatch):
    """Where the census learned on records every fed cell, their rows come from it, and the
    proof is the one a trajectory gives."""
    ram, s = image(KEPT_FAR)
    volatile = [range(0xD000, 0xE000)]
    plain = memo._fed(machine(ram), PLAY, 0, MAX_CYCLES, 31 * 37, volatile)
    seen = counted(monkeypatch)
    cells = [s["a"], s["b"], s["u"]]
    held = memo._fed(machine(ram), PLAY, 0, MAX_CYCLES, 31 * 37, volatile, {}, cells)
    assert seen["trajectory"] == [] and seen["learn"] == [31 * 37]
    assert plain is not None and held[2] == plain[2]
    assert list(held[0]) == list(plain[0]) and list(held[1]) == list(plain[1])
