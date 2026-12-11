"""Test helpers shared by several test modules."""

import numpy as np
from deity_informant import PcodeVM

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


def _addrs(addr, size):
    return [(addr + i) & 0xFFFF for i in range(size)]


class Observed(PcodeVM):
    """A VM logging the addresses it reads and writes in ``log`` as ``(reads, writes)``."""

    __slots__ = ("log",)

    def __init__(self, *args):
        super().__init__(*args)
        self.log = ([], [])

    def _rd(self, addr, sz):
        self.log[0].extend(_addrs(addr, sz))
        return PcodeVM._rd(self, addr, sz)

    def _wr(self, addr, val, sz):
        self.log[1].extend(_addrs(addr, sz))
        PcodeVM._wr(self, addr, val, sz)


def step_observed(mem, state, pc):
    """Step the instruction at ``pc`` of ``mem`` from ``state`` (a, x, y, p, sp) on an
    :class:`Observed` VM: ``(mpu, vm)``."""
    mpu = MPU(memory=bytearray(mem), pc=pc)
    vm = Observed(b"")
    for attr in ("mem", "reg", "uniq", "cycles", "volatile", "wlog"):
        if hasattr(mpu._vm, attr):
            setattr(vm, attr, getattr(mpu._vm, attr))
    if hasattr(vm, "volatile"):
        vm.volatile = False
    vm.dummies = False
    mpu._vm = vm
    mpu.a, mpu.x, mpu.y, mpu.p, mpu.sp = state
    mpu.step()
    return mpu, vm


def assemble_block(asm, mem, statements, org, labels, refs=None):
    """Assemble ``statements`` with ``asm`` into ``mem`` from ``org``: the address after them.
    A ``name:`` statement sets ``labels[name]`` to the next address; with ``refs``, each other
    statement is first formatted by ``str.format_map(refs)``."""
    pc = org
    for st in statements:
        if st.endswith(":"):
            labels[st[:-1]] = pc
            continue
        code = asm.assemble(st if refs is None else st.format_map(refs), pc)
        assert code is not None, st
        mem[pc : pc + len(code)] = code
        pc += len(code)
    return pc


def poke(mem, values):
    """Set ``mem[addr]`` for each ``{"m<hex addr>": value}`` of ``values`` (any one-character
    prefix)."""
    for addr, val in values.items():
        mem[int(addr[1:], 16)] = val


def load_program(mpu, statements, org):
    """Assemble ``statements`` into ``mpu``'s memory at ``org``: the address after them."""
    return assemble_block(Assembler(mpu), mpu.memory, statements, org, {})


def assemble_image(statements, org=0x0800, **mem):
    """64 KiB ``uint8`` memory with ``statements`` assembled from ``org`` and ``m<addr>=value``
    bytes poked: ``(mem, labels)``. A ``name:`` statement labels the next address, and
    ``labels["end"]`` is the address after the code."""
    labels, out = {}, np.zeros(0x10000, np.uint8)
    labels["end"] = assemble_block(Assembler(MPU()), out, statements, org, labels)
    poke(out, mem)
    return out, labels


def build_mpu(statements, org, mpu_class, **mem):
    """A ``mpu_class(pc=org)`` with ``statements`` assembled at ``org`` and ``m<addr>=value``
    bytes poked: ``(mpu, address after the code)``."""
    mpu = mpu_class(pc=org)
    end = load_program(mpu, statements, org)
    poke(mpu.memory, mem)
    return mpu, end


def run_to(mpu, end, limit=1000):
    """Step ``mpu`` until its PC is ``end``."""
    for _ in range(limit):
        if mpu.pc == end:
            return mpu
        mpu.step()
    raise AssertionError("did not reach %04X" % end)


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
    """64 KiB RAM with ``src`` (ACME, ``* = $1000`` prepended) assembled at ``$1000``."""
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


def play_songs(mem, syms, songs=(0, 1), frames=300, mpu_class=None):
    """Each of ``songs`` run on a fresh ``mpu_class`` over ``mem``: ``syms["init"]`` with the
    song in A, then ``frames`` calls of ``syms["play"]``. ``(mpus, union of their coverage)``."""
    from jennings.coverage import (  # pylint: disable=import-outside-toplevel
        CoverageMap,
        CoverageMPU,
        call,
    )

    mpus, cov = [], CoverageMap()
    for song in songs:
        mpu = (mpu_class or CoverageMPU)(memory=mem.tolist())
        call(mpu, syms["init"], a=song)
        for _ in range(frames):
            call(mpu, syms["play"])
        mpus.append(mpu)
        cov |= mpu.cov
    return mpus, cov
