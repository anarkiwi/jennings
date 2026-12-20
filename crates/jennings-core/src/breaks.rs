//! Breakpoints: execute addresses, and read and write watchpoints over address ranges with
//! value conditions, checked by the run drivers ([`crate::run_until`], [`crate::run_to_rts`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::bus::Bus;
use crate::cpu::Cpu;
use crate::device::access_offset;
use crate::run::AddrSet;

/// A condition on the byte an access reads or writes.
///
/// It holds when `v & mask == value & mask` (or differs, with `unequal`) and, with `changed`,
/// the written byte differs from the stored byte.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cond {
    pub mask: u8,
    pub value: u8,
    pub unequal: bool,
    pub changed: bool,
}

impl Cond {
    /// Any byte.
    pub const ANY: Cond = Cond {
        mask: 0,
        value: 0,
        unequal: false,
        changed: false,
    };

    /// Exactly `value`.
    pub fn eq(value: u8) -> Self {
        Cond {
            mask: 0xFF,
            value,
            ..Cond::ANY
        }
    }

    #[inline]
    pub fn holds(&self, v: u8, old: u8) -> bool {
        (!self.changed || v != old) && ((v ^ self.value) & self.mask == 0) != self.unequal
    }
}

/// A watchpoint: reads, writes or both of `lo..hi` (`hi` up to `0x10000`) meeting `cond`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watch {
    pub lo: u16,
    pub hi: u32,
    pub read: bool,
    pub write: bool,
    pub cond: Cond,
}

/// The access that met a watchpoint, or the instruction an execute breakpoint stopped before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    /// The instruction's start.
    pub pc: u16,
    /// The address accessed (an execute breakpoint's: `pc`).
    pub addr: u16,
    /// The byte read or written (an execute breakpoint's: the opcode).
    pub value: u8,
    pub write: bool,
    /// The cycle count at the access's bus cycle (an execute breakpoint's: the instruction's
    /// first).
    pub cycle: u64,
}

impl Hit {
    const SOME: u64 = 1 << 41;

    fn pack(&self) -> [u64; 2] {
        let w = Hit::SOME
            | (self.write as u64) << 40
            | (self.value as u64) << 32
            | (self.addr as u64) << 16
            | self.pc as u64;
        [w, self.cycle]
    }

    fn unpack([w, cycle]: [u64; 2]) -> Option<Self> {
        (w & Hit::SOME != 0).then_some(Hit {
            pc: w as u16,
            addr: (w >> 16) as u16,
            value: (w >> 32) as u8,
            write: w >> 40 & 1 != 0,
            cycle,
        })
    }
}

/// Execute breakpoints and watchpoints, and the last hit a run recorded.
#[derive(Default)]
pub struct Breaks {
    exec: AddrSet,
    execs: bool,
    reads: AddrSet,
    writes: AddrSet,
    watches: Arc<Vec<Watch>>,
    hit: [AtomicU64; 2],
}

impl Clone for Breaks {
    fn clone(&self) -> Self {
        let b = Breaks {
            exec: self.exec.clone(),
            execs: self.execs,
            reads: self.reads.clone(),
            writes: self.writes.clone(),
            watches: self.watches.clone(),
            hit: Default::default(),
        };
        if let Some(h) = self.hit() {
            b.record(h);
        }
        b
    }
}

impl Breaks {
    /// Execute breakpoints at `pcs`.
    pub fn at(pcs: impl IntoIterator<Item = u16>) -> Self {
        let mut b = Breaks::default();
        pcs.into_iter().for_each(|a| b.exec_at(a));
        b
    }

    /// Stop before executing the instruction at `pc`.
    pub fn exec_at(&mut self, pc: u16) {
        self.exec.insert(pc);
        self.execs = true;
    }

    /// Stop before executing any instruction in `lo..hi` (`hi` up to `0x10000`).
    pub fn exec_range(&mut self, lo: u32, hi: u32) {
        self.exec.insert_range(lo, hi);
        self.execs |= lo < hi.min(0x10000);
    }

    /// Stop after the instruction whose access meets `w`.
    pub fn watch(&mut self, w: Watch) {
        let hi = w.hi.min(0x10000);
        if w.read {
            self.reads.insert_range(w.lo as u32, hi);
        }
        if w.write {
            self.writes.insert_range(w.lo as u32, hi);
        }
        Arc::make_mut(&mut self.watches).push(w);
    }

    pub fn watches(&self) -> &[Watch] {
        &self.watches
    }

    /// Whether any execute breakpoint is set.
    pub fn has_exec(&self) -> bool {
        self.execs
    }

    /// Whether any watchpoint is set.
    pub fn has_watches(&self) -> bool {
        !self.watches.is_empty()
    }

    #[inline(always)]
    pub fn breaks_at(&self, pc: u16) -> bool {
        self.exec.contains(pc)
    }

    /// The last hit recorded, kept until [`Breaks::clear_hit`].
    pub fn hit(&self) -> Option<Hit> {
        Hit::unpack(self.hit.each_ref().map(|a| a.load(Ordering::Relaxed)))
    }

    pub fn clear_hit(&self) {
        self.hit[0].store(0, Ordering::Relaxed)
    }

    /// Record `h` as the last hit.
    pub fn record(&self, h: Hit) {
        let [w, c] = h.pack();
        self.hit[1].store(c, Ordering::Relaxed);
        self.hit[0].store(w, Ordering::Relaxed);
    }

    #[inline(always)]
    fn reads(&self, addr: u16) -> bool {
        self.reads.contains(addr)
    }

    #[inline(always)]
    fn writes(&self, addr: u16) -> bool {
        self.writes.contains(addr)
    }

    fn meets(&self, addr: u16, v: u8, old: u8, write: bool) -> bool {
        self.watches.iter().any(|w| {
            (if write { w.write } else { w.read })
                && (w.lo as u32..w.hi).contains(&(addr as u32))
                && w.cond.holds(v, old)
        })
    }
}

/// A [`Bus`] that checks each data, stack and vector access against `breaks`' watchpoints;
/// the first one met in a run is kept for the driver to stop on after its instruction.
pub struct WatchBus<'a, B: Bus> {
    inner: &'a mut B,
    breaks: &'a Breaks,
    cpu: *const Cpu,
    hit: Option<Hit>,
}

impl<'a, B: Bus> WatchBus<'a, B> {
    pub fn new(inner: &'a mut B, breaks: &'a Breaks) -> Self {
        WatchBus {
            inner,
            breaks,
            cpu: std::ptr::null(),
            hit: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn check(&mut self, addr: u16, v: u8, old: u8, write: bool) {
        if self.hit.is_some() || self.cpu.is_null() || !self.breaks.meets(addr, v, old, write) {
            return;
        }
        // SAFETY: `Bus::sync` set it for the instruction in progress, whose `Cpu` it does not
        // write until after its last access.
        let cpu = unsafe { &*self.cpu };
        let inner = &mut *self.inner;
        let at = access_offset(cpu, addr, write, |a| inner.fetched(a));
        self.hit = Some(Hit {
            pc: cpu.pc,
            addr,
            value: v,
            write,
            cycle: cpu.cycles + at as u64,
        });
    }

    #[inline(always)]
    fn read_with(&mut self, addr: u16, f: impl FnOnce(&mut B) -> u8) -> u8 {
        let v = f(self.inner);
        if self.breaks.reads(addr) {
            self.check(addr, v, v, false);
        }
        v
    }

    #[inline(always)]
    fn write_with(&mut self, addr: u16, v: u8, f: impl FnOnce(&mut B, u8)) {
        if self.breaks.writes(addr) {
            let old = self.inner.peek(addr);
            self.check(addr, v, old, true);
        }
        f(self.inner, v)
    }
}

impl<B: Bus> Bus for WatchBus<'_, B> {
    crate::forward_devices!(B, inner);

    const WATCHES: bool = true;

    #[inline(always)]
    fn take_hit(&mut self) -> Option<Hit> {
        let h = self.hit.take();
        if let Some(h) = h {
            self.breaks.record(h);
        }
        h
    }

    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.read_with(addr, |b| b.read(addr))
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.write_with(addr, v, |b, v| b.write(addr, v))
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.read_with(addr, |b| b.load(addr))
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.write_with(addr, v, |b, v| b.store(addr, v))
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.read_with(addr, |b| b.stack_read(addr))
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.write_with(addr, v, |b, v| b.stack_write(addr, v))
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        self.cpu = cpu;
        self.inner.sync(cpu)
    }

    #[inline(always)]
    fn target(&self, addr: u16) -> Option<i32> {
        self.inner.target(addr)
    }

    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.inner.peek(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.inner.poke(addr, v)
    }
}
