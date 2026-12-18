//! The CPU's view of the address space.

use crate::breaks::Hit;
use crate::cpu::Cpu;

/// A 64 KiB address space the [`Cpu`](crate::Cpu) runs on.
///
/// `read`/`write` are the accesses that are neither instruction fetch, data nor
/// stack: interrupt vectors and the `JMP (ind)` pointer. The classified methods
/// default to them, so a plain memory implements only `read` and `write`;
/// a bus that tells them apart (observers see data `LOAD`/`STORE` only)
/// overrides the rest.
pub trait Bus {
    /// Whether this bus, or one under it, has devices ([`crate::device::DevBus`]): only then
    /// does the CPU call [`Bus::begin`] and [`Bus::settle`] around each instruction.
    const DEVICES: bool = false;

    /// Whether this bus, or one under it, checks watchpoints ([`crate::WatchBus`]): only then
    /// do the drivers ask [`Bus::take_hit`] after each instruction.
    const WATCHES: bool = false;

    fn read(&mut self, addr: u16) -> u8;
    fn write(&mut self, addr: u16, v: u8);

    /// Opcode and operand bytes.
    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.read(addr)
    }

    /// A data `LOAD` (operand reads, `(zp)` pointer bytes).
    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.read(addr)
    }

    /// A data `STORE`.
    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.write(addr, v)
    }

    /// A pull from page 1 by `PLA`/`PLP`.
    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.read(addr)
    }

    /// A push to page 1 by `PHA`/`PHP`. (`JSR`/`RTS`/`BRK`/`RTI` and interrupt frames use `read`/`write`.)
    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.write(addr, v)
    }

    /// Instruction (or interrupt) boundary: `cpu` as it is before it executes.
    ///
    /// Every instruction and interrupt calls it before its first non-fetch access and
    /// writes `*cpu` only after its last, so a pointer kept from here reads the
    /// instruction-start registers from inside any of its accesses.
    #[inline(always)]
    fn sync(&mut self, _cpu: &Cpu) {}

    /// Where the current instruction's access of `addr` goes when this bus redirects it
    /// ([`crate::Accesses`]): None as it is, else the source address or [`crate::ZERO`].
    #[inline(always)]
    fn target(&self, _addr: u16) -> Option<i32> {
        None
    }

    /// The byte a write to `addr` replaces, read as the host would (no watch or observer).
    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.read(addr)
    }

    /// The watchpoint hit of the instruction just run, if any (with [`Bus::WATCHES`] only).
    #[inline(always)]
    fn take_hit(&mut self) -> Option<Hit> {
        None
    }

    /// The byte an opcode fetch of `addr` reads, without side effects.
    #[inline(always)]
    fn fetched(&mut self, addr: u16) -> u8 {
        self.peek(addr)
    }

    /// Set the byte at `addr` as the host would (no watch or observer).
    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.write(addr, v)
    }

    /// Before an instruction (with [`Bus::DEVICES`] only).
    #[inline(always)]
    fn begin(&mut self, _cpu: &Cpu) {}

    /// Before an interrupt sequence (with [`Bus::DEVICES`] only); its accesses follow `BRK`'s
    /// bus cycles.
    #[inline(always)]
    fn begin_interrupt(&mut self, _cpu: &Cpu) {}

    /// The lines ([`crate::LINE_IRQ`], [`crate::LINE_NMI`], [`crate::LINE_SO`]) devices on this
    /// bus drive (with [`Bus::DEVICES`] only).
    #[inline(always)]
    fn drives(&self) -> u32 {
        0
    }

    /// The `which` lines the devices drive as they stand on the CPU's cycle count `t`: IRQ
    /// and NMI low, and SO's falling edges since last asked (with [`Bus::DEVICES`] only).
    #[inline(always)]
    fn lines(&mut self, _t: u64, _which: u32) -> u32 {
        0
    }

    /// Whether the host may change the lines while the CPU runs ([`Bus::host_lines`]).
    const HOST_LINES: bool = false;

    /// After an instruction (with [`Bus::HOST_LINES`] only): apply the [`crate::LineOp`]s the
    /// host asked for during it.
    #[inline(always)]
    fn host_lines(&mut self, _cpu: &mut Cpu) {}

    /// After an instruction of `n` cycles (with [`Bus::DEVICES`] only): the cycles stolen.
    #[inline(always)]
    fn settle(&mut self, _n: u32) -> u32 {
        0
    }

    /// A call enters with the cycle count at `cycles`.
    #[inline(always)]
    fn entry(&mut self, _cycles: u64) {}

    /// A call returns with the cycle count at `cycles`, just past its final `RTS`.
    #[inline(always)]
    fn leave(&mut self, _cycles: u64) {}

    /// Whether a device answers `addr` with the 6510 port as it is.
    #[inline(always)]
    fn mapped(&mut self, _addr: u16) -> bool {
        false
    }

    /// Whether whether a device answers `addr` depends on the 6510 port at `$00`/`$01`.
    #[inline(always)]
    fn ranged(&self, _addr: u16) -> bool {
        false
    }

    /// Whether no cycle can be stolen while the CPU runs `n` cycles from the count `cycles`.
    #[inline(always)]
    fn quiet(&mut self, _cycles: u64, _n: u64) -> bool {
        true
    }

    /// Whether a device was accessed or a cycle stolen since last asked.
    #[inline(always)]
    fn touched(&mut self) -> bool {
        false
    }

    /// Whether the last instruction accessed a device.
    #[inline(always)]
    fn stepped_device(&self) -> bool {
        false
    }

    /// The devices' whole state, to put back with [`Bus::load_devices`].
    fn save_devices(&mut self) -> Vec<u8> {
        Vec::new()
    }

    /// Put back what [`Bus::save_devices`] gave.
    fn load_devices(&mut self, _state: &[u8]) {}

    /// Append the devices' part of the state the next call enters with.
    fn device_state(&mut self, _out: &mut Vec<u8>) {}

    /// Whether a device part became part of the state since last asked.
    fn grew(&mut self) -> bool {
        false
    }

    /// `(addr, old, new)` of the writes devices made to memory as the last call left, taken.
    fn take_driven(&mut self) -> Vec<(u16, u8, u8)> {
        Vec::new()
    }

    /// A, X, Y and P the call just entered starts with, where a device gives them.
    fn entry_regs(&mut self) -> Option<[u8; 4]> {
        None
    }

    /// Whether a load reached a device's input since last asked.
    fn read_input(&mut self) -> bool {
        false
    }
}

/// The [`Bus`] methods a bus over `self.$inner` passes on for devices.
#[macro_export]
#[doc(hidden)]
macro_rules! forward_devices {
    ($inner:ty, $($f:tt)+) => {
        const DEVICES: bool = <$inner as $crate::Bus>::DEVICES;
        const HOST_LINES: bool = <$inner as $crate::Bus>::HOST_LINES;

        #[inline(always)]
        fn fetched(&mut self, addr: u16) -> u8 {
            self.$($f)+.fetched(addr)
        }

        #[inline(always)]
        fn begin_interrupt(&mut self, cpu: &$crate::Cpu) {
            self.$($f)+.begin_interrupt(cpu)
        }

        #[inline(always)]
        fn drives(&self) -> u32 {
            self.$($f)+.drives()
        }

        #[inline(always)]
        fn lines(&mut self, t: u64, which: u32) -> u32 {
            self.$($f)+.lines(t, which)
        }

        #[inline(always)]
        fn host_lines(&mut self, cpu: &mut $crate::Cpu) {
            self.$($f)+.host_lines(cpu)
        }

        #[inline(always)]
        fn begin(&mut self, cpu: &$crate::Cpu) {
            self.$($f)+.begin(cpu)
        }

        #[inline(always)]
        fn settle(&mut self, n: u32) -> u32 {
            self.$($f)+.settle(n)
        }

        #[inline(always)]
        fn entry(&mut self, cycles: u64) {
            self.$($f)+.entry(cycles)
        }

        #[inline(always)]
        fn leave(&mut self, cycles: u64) {
            self.$($f)+.leave(cycles)
        }

        #[inline(always)]
        fn entry_regs(&mut self) -> Option<[u8; 4]> {
            self.$($f)+.entry_regs()
        }

        #[inline(always)]
        fn take_driven(&mut self) -> Vec<(u16, u8, u8)> {
            self.$($f)+.take_driven()
        }
    };
}

impl Bus for [u8; 0x10000] {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self[addr as usize]
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self[addr as usize] = v
    }
}
