"""jennings.memo.flow: every access and edge of a routine, against the brute-force orbit."""

import random

import pytest

from helpers import COUNTERS, image
from jennings import memo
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
