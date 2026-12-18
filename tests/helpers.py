"""Test helpers shared by several test modules."""

import numpy as np

from jennings.acme import assemble
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU

#: The test programs' I/O block: their device registers and inputs live here.
IO = range(0xB000, 0xC000)


def flags(p):
    """The C, Z, I, D, V, N bits of status ``p``."""
    return (p & 1, (p >> 1) & 1, (p >> 2) & 1, (p >> 3) & 1, (p >> 6) & 1, (p >> 7) & 1)


def mk_p(rng):
    """A random status byte (B clear, U set, D clear)."""
    b = rng.integers(0, 2, 6)
    return int(b[0] | (b[1] << 1) | (b[2] << 2) | 0x20 | (b[4] << 6) | (b[5] << 7))


def regs(mpu):
    """``(a, x, y, sp)`` followed by the :func:`flags` of ``mpu``."""
    return (mpu.a, mpu.x, mpu.y, mpu.sp) + flags(mpu.p)


def load_regs(mpu, mem, a, x, y, sp, p, pc):
    """Put ``mem`` and the registers into ``mpu``."""
    mpu.memory[:] = mem
    mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p, mpu.pc = a, x, y, sp, p, pc


def check_regeneration_is_a_noop(gen):
    """The generator module ``gen``'s checked-in output is what it generates now."""
    assert gen.OUT.read_text() == gen.generate()
    assert gen.main(["--check"]) == 0


def check_flags_a_stale_file(gen, monkeypatch, name):
    """``gen.main(["--check"])`` fails on a stale ``name`` next to the real output."""
    monkeypatch.setattr(gen, "OUT", gen.OUT.with_name(name))
    gen.OUT.write_text("stale")
    try:
        assert gen.main(["--check"]) == 1
    finally:
        gen.OUT.unlink()


def image(src, ram=None):
    """Address-space RAM with ``src`` (ACME, ``* = $1000`` prepended) assembled at ``$1000``."""
    out, syms = assemble("* = $1000\n" + src, cpu="6510")
    ram = bytearray(0x10000) if ram is None else bytearray(ram)
    ram[0x1000 : 0x1000 + len(out)] = out
    return ram, syms


#: Two independent counters, of periods 3 and 5, for :func:`image`.
COUNTERS = """
    inc c3
    lda c3
    cmp #3
    bne +
    lda #0
    sta c3
+   dec c5
    bpl +
    lda #4
    sta c5
+   rts
c3 !byte 0
c5 !byte 4
"""


def machine_state(mpu):
    """Registers, cycle and instruction counts, and all of memory: what a replay or a sync
    must reproduce."""
    regs_ = (mpu.pc, mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p, mpu.processorCycles, mpu.steps)
    return regs_, bytes(mpu.memory[0:0x10000])
