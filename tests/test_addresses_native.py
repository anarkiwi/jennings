"""The addresses an instruction touches, by the ISA, are the native core's accesses."""

import numpy as np
from deity_informant_6502 import isa
from deity_informant_6502.isa import OPCODES
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory


def _bases(img, pc, addrs):
    """The base of each access ``addrs`` of the instruction at ``pc`` by its mode in
    ``OPCODES``: the operand of an indexed absolute or zero-page mode, the pointer word of
    ``(zp),Y`` after its two pointer loads, else the address."""
    md = OPCODES[int(img[pc])][1]
    b1, b2 = int(img[(pc + 1) & 0xFFFF]), int(img[(pc + 2) & 0xFFFF])
    if md == "indy":
        word = int(img[b1]) | int(img[(b1 + 1) & 0xFF]) << 8
        return addrs[:2] + [word] * (len(addrs) - 2)
    fixed = {"absx": b1 | b2 << 8, "absy": b1 | b2 << 8, "zpx": b1, "zpy": b1}.get(md)
    return [a if fixed is None else fixed for a in addrs]


def test_addresses_are_the_native_cores_accesses():
    """Every opcode from random states, page and zero-page edges included: the addresses
    are those the native core reads or writes (watch callbacks, which see every access
    but fetches), and its logged data loads and stores are ``data`` plus page-zero
    pointers."""
    rng = np.random.default_rng(1)
    mem = NativeMemory()
    mpu = MPU(memory=mem)
    seen = set()
    mem.subscribe_to_read(range(0x10000), seen.add)
    mem.subscribe_to_write(range(0x10000), lambda a, v: seen.add(a))
    for op in range(256):
        for t in range(16):
            img = rng.integers(0, 256, 0x10000, dtype=np.uint8)
            pc = int(rng.integers(0x200, 0x10000))
            if t < 4:
                pc = (pc & 0xFF00) | 0xFE + (t & 1)
            img[pc] = op
            if t % 3 == 0:
                img[(pc + 1) & 0xFFFF] = 0xFF
            a, x, y, sp = (int(v) for v in rng.integers(0, 256, 4))
            sp = (0, 1, 0xFE, 0xFF)[t % 4] if t % 5 == 0 else sp
            img[0x100 | (sp + 2) & 0xFF], img[0x100 | (sp + 1) & 0xFF] = 0x00, 0x01
            want = isa.addresses(img, pc, x, y, sp, a)
            # run_to_rts pushes its return address above SP, so its SP must not wrap.
            for logged in (False, True)[: 2 if sp < 0xFE else 1]:
                mem.write(0, img.tobytes())
                mpu.jammed = False
                mpu.a, mpu.x, mpu.y, mpu.p = a, x, y, 0x24
                if logged:
                    mpu.sp = (sp + 2) & 0xFF
                    _, log, bases = mpu.run_to_rts_accesses(pc, a, 0, bases=True)
                    got = {k & 0xFFFF for k in log}
                    zp = want["ptr"] if OPCODES[op][1] in ("indx", "indy") else []
                    assert got == set(want["data"] + zp), (hex(op), hex(pc))
                    assert list(bases) == _bases(img, pc, [k & 0xFFFF for k in log]), hex(op)
                else:
                    mpu.pc, mpu.sp = pc, sp
                    seen.clear()
                    mpu.step()
                    assert seen == set(want["data"] + want["ptr"] + want["stack"]), (
                        hex(op),
                        hex(pc),
                    )
