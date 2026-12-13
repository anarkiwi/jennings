"""jennings.coverage.facts: the values bytes hold as an entry's calls write them, against py65."""

import random

import numpy as np
import pytest

import helpers as H
from test_memo import _soup
from jennings.coverage import components as C
from jennings.coverage import facts as F
from jennings.devices.mpu6502 import Census, NativeMPU, Stored
from jennings.memory import NATIVE, NativeMemory

py65 = pytest.importorskip("py65.devices.mpu6502")
py65_memory = pytest.importorskip("py65.memory")

pytestmark = pytest.mark.skipif(not NATIVE, reason="native core not built")

#: Play writing by a read-modify-write, indexed, indirect, a push and into its own code, which
#: it also loads and branches on.
WRITER = """
play:
    ldy patch+1
    beq zero
zero:
    inc cnt
    lda cnt
    and #3
    tax
    lda tab,x
    sta buf,x
    asl buf+1
    sta patch+1
patch:
    lda #0
    pha
    pla
    txa
    tay
    lda cnt
    sta ($fb),y
    rts
cnt !byte 0
tab !byte 1, 2, 3, 4
buf !byte 0, 0, 0, 0
dst !byte 0, 0, 0, 0
"""

#: The ranges no state is carried in.
VOLATILE = ((0xB000, 0xC000),)


def _writer():
    """(image, play, symbols) of :data:`WRITER`, its pointer at ``dst``."""
    ram, syms = H.image(WRITER)
    ram[0xFB], ram[0xFC] = syms["dst"] & 0xFF, syms["dst"] >> 8
    return bytes(ram), syms["play"], syms


def held_py65(image, pc, calls, mask, max_steps=100_000):
    """``{addr: values}`` of the bytes of `mask`: the value each holds in `image` and every
    value py65 writes to it over `calls` calls of `pc` with ``A = 0``, each pushing the
    return ``run_to_rts`` pushes and ending at the RTS that pops it."""
    held = {int(a): {image[a]} for a in np.flatnonzero(mask)}
    mem = py65_memory.ObservableMemory(subject=bytearray(image))
    mem.subscribe_to_write(list(held), lambda a, v: held[a].add(v))
    mpu = py65.MPU(memory=mem)
    for _ in range(calls):
        start = mpu.sp
        for byte in (0x00, 0x01):
            mem[0x100 | mpu.sp] = byte
            mpu.sp = (mpu.sp - 1) & 0xFF
        mpu.a, mpu.pc = 0, pc
        for _ in range(max_steps):
            if mpu.sp == start:
                break
            mpu.step()
        else:
            raise AssertionError("a call did not return")
    return {a: tuple(sorted(v)) for a, v in held.items()}


def _mask(*spans):
    """bool [65536] of the half-open `spans`."""
    mask = np.zeros(0x10000, bool)
    for lo, hi in spans:
        mask[lo:hi] = True
    return mask


def test_stored_values_are_py65s_over_more_than_a_chunk():
    """Every byte of the program, its pointer and the stack holds what py65 writes there
    over more calls than one native chunk, by each means of writing; a byte never written
    holds its start value alone."""
    image, play, syms = _writer()
    mask = _mask((0x1000, syms["dst"] + 4), (0xF0, 0x100), (0x1F0, 0x200))
    calls = C.CHUNK + 9
    got = F.stored_values(image, play, calls, mask)
    assert got == held_py65(image, play, calls, mask)
    assert got[syms["cnt"]] == tuple(range(256))
    assert {2, 4} <= set(got[syms["buf"] + 1])
    assert got[syms["patch"] + 1] == (0, 1, 2, 3, 4)
    assert got[syms["dst"] + 3] == (0, *range(3, 256, 4))
    assert got[syms["tab"]] == (1,) and got[0xFB] == (image[0xFB],)


@pytest.mark.parametrize("seed", range(12))
def test_stored_values_are_py65s_on_random_routines(seed):
    """Random routines of counters, indexed tables, pushes, subroutines and stores into their
    own operands: each byte of them and of the stack page holds what py65 writes there."""
    ram, syms = H.image("    inc imm0+1\n    sta imm1+1\n" + _soup(random.Random(seed)))
    mask = _mask((0x1000, syms["c0"] + 8), (0x100, 0x200))
    calls = 12 + seed * 20
    got = F.stored_values(bytes(ram), 0x1000, calls, mask)
    assert got == held_py65(bytes(ram), 0x1000, calls, mask)
    assert any(len(v) > 1 for v in got.values())


def test_a_census_runs_along_and_a_call_that_does_not_return_fails_it():
    """With a fresh census the calls are added to it as they run alone; a census already run
    is not run along; a call that does not return ends the run and fails the census."""
    image, play, _ = _writer()
    mask = _mask((0x1000, 0x1100))
    want = F.stored_values(image, play, 40, mask)
    ran = C.Calls(image, play, max_cycles=F.MAX_CYCLES)
    assert F.stored_values(image, play, 40, mask, ran=ran) == want and ran.calls == 40
    alone = C.Calls(image, play, max_cycles=F.MAX_CYCLES).run(40)
    assert ran.census.firsts() == alone.census.firsts()
    assert F.stored_values(image, play, 40, mask, ran=alone) == want and alone.calls == 40
    ram, syms = H.image("play:\n    inc cell\n    jmp play\ncell !byte 0\n")
    spin = C.Calls(ram, syms["play"], max_cycles=1000)
    one = _mask((syms["cell"], syms["cell"] + 1))
    got = F.stored_values(ram, syms["play"], 4, one, max_cycles=1000, ran=spin)
    assert spin.failed is not None and spin.calls == 1 and len(got[syms["cell"]]) > 1


def test_the_core_refuses_a_census_of_other_calls_and_bad_sizes():
    """A census that has run other calls than the observer, or a mask or start of another
    size, is refused; an empty mask observes no byte."""
    image, play, _ = _writer()
    mpu = NativeMPU(memory=NativeMemory(image))
    got = Stored(bytes(0x10000), image)
    cen = Census([])
    mpu.census(cen, play, 0, F.MAX_CYCLES, 2)
    with pytest.raises(ValueError, match="other calls"):
        mpu.stored_calls(got, play, 0, F.MAX_CYCLES, 1, cen)
    with pytest.raises(ValueError, match="64 KiB"):
        Stored(bytes(10), image)
    assert mpu.stored_calls(got, play, 0, F.MAX_CYCLES, 3) == "sp" and got.calls == 3
    assert got.values() == (b"", b"")


def test_data_values_bound_the_feed_and_the_code_play_loads():
    """The data bytes play stores, over its certificate's calls: those of the feed with
    py65's values, the rest open, the operand play patches among them as play loads it, the
    census run along."""
    image, play, syms = _writer()
    cert, _ = F.certificate(image, play, VOLATILE)
    facts = F.certify([image], play, VOLATILE, memo_limit=0)
    ran = C.Calls(image, play, max_cycles=F.MAX_CYCLES)
    values, open_ = F.data_values(image, play, cert, facts, VOLATILE, calls=ran)
    loaded, stored, code = F.footprint(facts, image)
    assert stored[syms["patch"] + 1] and code[syms["patch"] + 1] and loaded[syms["patch"] + 1]
    data = np.flatnonzero(stored & (~code | loaded) & ~_mask((0x100, 0x200))).tolist()
    assert sorted([*values, *open_]) == data and set(values).isdisjoint(open_)
    assert syms["patch"] + 1 in values
    assert set(values) <= set(cert.feed) and not set(open_) & set(cert.feed)
    assert syms["cnt"] in values
    mask = _mask(*((a, a + 1) for a in values))
    assert cert.masks == ((syms["cnt"], 0x03),)
    assert values == F.widened(held_py65(image, play, int(cert.calls), mask), cert.masks)
    assert values[syms["cnt"]] == tuple(range(256))
    assert ran.calls == cert.calls


def test_data_values_in_the_shared_pass_are_those_of_their_own():
    """Asked of a :class:`~jennings.coverage.facts.Passes` before its first pass, the stored
    values are observed in that pass, with its census, and equal those of a pass of their own;
    asked after, they take a pass of their own."""
    image, play, _ = _writer()
    cert, _ = F.certificate(image, play, VOLATILE)
    facts = F.certify([image], play, VOLATILE, memo_limit=0)
    alone = F.data_values(image, play, cert, facts, VOLATILE)
    ran = C.Calls(image, play, max_cycles=F.MAX_CYCLES)
    passes = F.Passes(image, play, cert, facts, calls=ran)
    assert F.data_values(image, play, cert, facts, VOLATILE, passes=passes) == alone
    assert ran.calls == cert.calls and len(passes.got) == 1
    assert F.data_values(image, play, cert, facts, VOLATILE, passes=passes) == alone
    assert passes.valued(int(cert.calls)).stored() is not None
