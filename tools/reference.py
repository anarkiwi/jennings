"""The P-Code reference MPU the native core is checked against: the py65 surface over
:class:`~cloudchaymber.vm.PcodeVM` on any indexable memory, every access made one by one."""

from cloudchaymber.isa import lift
from cloudchaymber.vm import PcodeVM
from jennings.devices.mpu6502 import Py65
from jennings.opcodes import OPCODES

__all__ = ["PcodeMPU", "JAM"]

# PcodeVM.reg indices: 0-3 A/X/Y/SP; flags C/Z/I/D/B/V/N at 8-14.
_A, _X, _Y, _SP = 0, 1, 2, 3
_FC, _FZ, _FI, _FD, _FB, _FV, _FN = 8, 9, 10, 11, 12, 13, 14

JAM = frozenset(op for op, (mn, _md) in OPCODES.items() if mn == "JAM")


class PcodeMPU(Py65):
    """The py65 ``MPU`` surface over :class:`~cloudchaymber.vm.PcodeVM` on any indexable memory,
    whose accesses (and an ``ObservableMemory``'s observers) the engine makes one by one."""

    VM = PcodeVM

    def __init__(self, memory=None, pc=0x0000):
        super().__init__()
        self.processorCycles = 0
        self.jammed = False
        self.pc = 0

        # Engine runs on the caller's memory so ObservableMemory observers fire.
        self._vm = self.VM(b"")
        self._cache = {}
        if memory is None:
            memory = 0x10000 * [0x00]
        self.memory = memory

        self.start_pc = pc
        self.reset()

    @property
    def memory(self):
        return self._memory

    @memory.setter
    def memory(self, mem):
        self._memory = mem
        self._vm.mem = mem

    @property
    def bus_dummies(self):
        """Whether the engine makes an instruction's dummy bus accesses (the throw-away reads and
        a read-modify-write's dummy write) besides its data accesses. Clear it when the memory is
        a machine that places them on its own cycles."""
        return self._vm.dummies

    @bus_dummies.setter
    def bus_dummies(self, v):
        self._vm.dummies = bool(v)

    @property
    def a(self):
        return self._vm.reg[_A]

    @a.setter
    def a(self, v):
        self._vm.reg[_A] = v & self.byteMask

    @property
    def x(self):
        return self._vm.reg[_X]

    @x.setter
    def x(self, v):
        self._vm.reg[_X] = v & self.byteMask

    @property
    def y(self):
        return self._vm.reg[_Y]

    @y.setter
    def y(self, v):
        self._vm.reg[_Y] = v & self.byteMask

    @property
    def sp(self):
        return self._vm.reg[_SP]

    @sp.setter
    def sp(self, v):
        self._vm.reg[_SP] = v & self.byteMask

    @property
    def p(self):
        r = self._vm.reg
        return (
            r[_FC]
            | (r[_FZ] << 1)
            | (r[_FI] << 2)
            | (r[_FD] << 3)
            | (r[_FV] << 6)
            | (r[_FN] << 7)
            | self.UNUSED
            | self.BREAK
        )

    @p.setter
    def p(self, v):
        r = self._vm.reg
        r[_FC] = v & 1
        r[_FZ] = (v >> 1) & 1
        r[_FI] = (v >> 2) & 1
        r[_FD] = (v >> 3) & 1
        r[_FV] = (v >> 6) & 1
        r[_FN] = (v >> 7) & 1

    def reset(self):
        self.pc = self.start_pc
        if self.pc is None:
            self.pc = self.WordAt(self.RESET)
        r = self._vm.reg
        r[_A] = r[_X] = r[_Y] = 0
        r[_SP] = self.byteMask
        for i in (_FC, _FZ, _FI, _FD, _FB, _FV, _FN):
            r[i] = 0
        self._vm.cycles = 0
        self.processorCycles = 0
        self.jammed = False

    def _push(self, value):
        self._memory[self.spBase + self._vm.reg[_SP]] = value & self.byteMask
        self._vm.reg[_SP] = (self._vm.reg[_SP] - 1) & self.byteMask

    def _push_word(self, value):
        self._push(value >> self.BYTE_WIDTH)
        self._push(value)

    def irq(self):
        if self._vm.reg[_FI]:
            return
        self._interrupt(self.IRQ)

    def nmi(self):
        self._interrupt(self.NMI)

    def _interrupt(self, vector):
        self._push_word(self.pc)
        self._push((self.p & ~self.BREAK) | self.UNUSED)
        self._vm.reg[_FI] = 1
        self.pc = self.WordAt(vector)
        self.processorCycles += 7

    def step(self):
        pc = self.pc & self.addrMask
        if self._memory[pc] in JAM:
            # JAM/KIL: flag lock-up, skip a byte + charge cycles (py65-style) so drivers don't hang.
            self.jammed = True
            self.pc = (pc + 1) & self.addrMask
            self._vm.cycles += 2
            self.processorCycles += 2
            return self
        before = self._vm.cycles
        self.pc = self._vm.step(pc, self._cache, lift)
        self.processorCycles += self._vm.cycles - before
        return self
