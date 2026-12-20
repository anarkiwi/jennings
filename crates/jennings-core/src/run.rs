//! Run-until drivers: step a [`Cpu`] until a stop condition, checked per instruction.

use std::cell::Cell;
use std::sync::Arc;

use crate::breaks::{Breaks, Hit};
use crate::bus::Bus;
use crate::cpu::Cpu;

/// A set of 16-bit addresses (a 64 Ki-bit bitmap).
#[derive(Clone)]
pub struct AddrSet(Arc<[u64; 1024]>);

impl Default for AddrSet {
    fn default() -> Self {
        AddrSet(Arc::new([0; 1024]))
    }
}

impl AddrSet {
    pub fn insert(&mut self, a: u16) {
        Arc::make_mut(&mut self.0)[a as usize >> 6] |= 1 << (a & 63);
    }

    /// Insert every address in the half-open range `[lo, hi)` (`hi` up to `0x10000`).
    pub fn insert_range(&mut self, lo: u32, hi: u32) {
        let hi = hi.min(0x10000);
        if lo >= hi {
            return;
        }
        let words = Arc::make_mut(&mut self.0);
        crate::flat::set_range(Cell::from_mut(&mut words[..]).as_slice_of_cells(), lo, hi);
    }

    #[inline(always)]
    pub fn contains(&self, a: u16) -> bool {
        self.0[a as usize >> 6] >> (a & 63) & 1 != 0
    }
}

impl FromIterator<u16> for AddrSet {
    fn from_iter<I: IntoIterator<Item = u16>>(it: I) -> Self {
        let mut s = AddrSet::default();
        it.into_iter().for_each(|a| s.insert(a));
        s
    }
}

/// Why a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// More than `max_cycles` elapsed.
    Cycles,
    /// PC reached an execute breakpoint (before executing it).
    Pc,
    /// An instruction read a byte meeting a read watchpoint (after it).
    Read,
    /// An instruction wrote a byte meeting a write watchpoint (after it).
    Write,
    /// `max_steps` instructions ran.
    Steps,
    /// SP rose above `sp_above`; of a call, by the RTS of its own frame ([`returned`]).
    Sp,
    /// A call's SP rose above its frame otherwise: a pull, an RTI, an RTS of another frame.
    Left,
    /// A JAM executed.
    Jam,
    /// The `stopped` probe asked to stop after an instruction.
    Stopped,
    /// An instruction left both PC and SP unchanged (`JMP *`, a branch to itself).
    Idle,
    /// The I flag is clear (checked before an instruction).
    Irq,
}

/// Per-instruction record of a run: one row per executed instruction.
///
/// `pc` and `cycles` are those at the instruction's start; with `regs`, A/X/Y/SP/P
/// are those after it.
#[derive(Default)]
pub struct Trace {
    pub regs: bool,
    pub pc: Vec<u16>,
    pub cycles: Vec<u64>,
    pub a: Vec<u8>,
    pub x: Vec<u8>,
    pub y: Vec<u8>,
    pub sp: Vec<u8>,
    pub p: Vec<u8>,
}

impl Trace {
    pub fn new(regs: bool) -> Self {
        Trace {
            regs,
            ..Trace::default()
        }
    }

    #[inline(always)]
    fn start(&mut self, cpu: &Cpu) {
        self.pc.push(cpu.pc);
        self.cycles.push(cpu.cycles);
    }

    #[inline(always)]
    fn end(&mut self, cpu: &Cpu) {
        if self.regs {
            self.a.push(cpu.a);
            self.x.push(cpu.x);
            self.y.push(cpu.y);
            self.sp.push(cpu.sp);
            self.p.push(cpu.p());
        }
    }
}

/// The PC the RTS of a call's own frame returns to: one past the return [`run_to_rts`] pushes.
pub const HOME: u16 = 0x0002;

/// How a call that started with SP at `start` ended once its SP rose above its frame:
/// [`Stop::Sp`] where SP is `start` again and PC is [`HOME`], as the RTS of its own frame
/// leaves them, else [`Stop::Left`].
#[inline(always)]
pub fn returned(cpu: &Cpu, start: i32) -> Stop {
    if cpu.sp as i32 == start && cpu.pc == HOME {
        Stop::Sp
    } else {
        Stop::Left
    }
}

/// A periodic IRQ: taken (unless masked) once the cycle count reaches `due`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Periodic {
    pub period: u64,
    pub due: u64,
}

/// Stop conditions; the boundary checks run in field order before each instruction.
///
/// `irq`, after each instruction, calls [`Cpu::irq`] when `due` is reached and
/// advances `due` by `period` (a masked IRQ is dropped, as `MPU.irq()` does).
#[derive(Default)]
pub struct Until<'a> {
    pub sp_above: Option<i32>,
    pub max_cycles: Option<u64>,
    /// Execute breakpoints checked before each instruction; a run on a [`crate::WatchBus`]
    /// over the same breaks also stops after an instruction that met a watchpoint. The hit is
    /// recorded in the breaks ([`Breaks::hit`]).
    pub breaks: Option<&'a Breaks>,
    /// Stop after this many instructions.
    pub max_steps: Option<u64>,
    pub stop_on_jam: bool,
    /// Stop after an instruction that leaves PC and SP as they were.
    pub stop_on_idle: bool,
    /// Stop before an instruction when the I flag is clear.
    pub stop_on_irq: bool,
    pub irq: Option<Periodic>,
    pub trace: Option<&'a mut Trace>,
}

/// Step until a condition in `until` holds or `stopped()` returns true after an instruction.
pub fn run_until<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    until: &mut Until,
    stopped: S,
) -> Stop {
    let full = until.sp_above.is_some()
        || until.max_steps.is_some()
        || until.stop_on_irq
        || until.stop_on_idle
        || until.trace.is_some();
    let exec = until.breaks.is_some_and(Breaks::has_exec);
    match (full, exec) {
        (true, _) => run::<true, true, B, S>(cpu, bus, until, stopped),
        (false, true) => run::<false, true, B, S>(cpu, bus, until, stopped),
        (false, false) => run::<false, false, B, S>(cpu, bus, until, stopped),
    }
}

/// [`run_until`] with execute breakpoints checked only when `EXEC`, and the other
/// per-instruction checks than cycles, IRQ, watchpoints, `stopped` and JAM compiled in only
/// when `FULL`.
#[inline(always)]
fn run<const FULL: bool, const EXEC: bool, B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    until: &mut Until,
    mut stopped: S,
) -> Stop {
    let end = until
        .max_cycles
        .map_or(u64::MAX, |m| cpu.cycles.saturating_add(m).saturating_add(1));
    let steps = until
        .max_steps
        .map_or(u64::MAX, |m| cpu.steps.saturating_add(m));
    let breaks = until.breaks;
    let period = until.irq.map_or(0, |p| p.period);
    let mut due = until.irq.map_or(u64::MAX, |p| p.due);
    let stop = loop {
        if FULL && until.sp_above.is_some_and(|t| cpu.sp as i32 > t) {
            break Stop::Sp;
        }
        if cpu.cycles >= end {
            break Stop::Cycles;
        }
        if EXEC {
            if let Some(b) = breaks.filter(|b| b.breaks_at(cpu.pc)) {
                b.record(Hit {
                    pc: cpu.pc,
                    addr: cpu.pc,
                    value: bus.fetched(cpu.pc),
                    write: false,
                    cycle: cpu.cycles,
                });
                break Stop::Pc;
            }
        }
        if FULL && cpu.steps >= steps {
            break Stop::Steps;
        }
        if FULL && until.stop_on_irq && cpu.i == 0 {
            break Stop::Irq;
        }
        let jams = cpu.jams;
        let (pc0, sp0) = (cpu.pc, cpu.sp);
        if FULL {
            if let Some(t) = until.trace.as_deref_mut() {
                t.start(cpu);
            }
        }
        cpu.step(bus);
        if FULL {
            if let Some(t) = until.trace.as_deref_mut() {
                t.end(cpu);
            }
        }
        if cpu.cycles >= due {
            cpu.irq(bus);
            due += period;
        }
        if B::WATCHES {
            if let Some(h) = bus.take_hit() {
                break if h.write { Stop::Write } else { Stop::Read };
            }
        }
        if stopped() {
            break Stop::Stopped;
        }
        if until.stop_on_jam && cpu.jams != jams {
            break Stop::Jam;
        }
        if FULL && until.stop_on_idle && cpu.pc == pc0 && cpu.sp == sp0 {
            break Stop::Idle;
        }
    };
    if let Some(p) = until.irq.as_mut() {
        p.due = due;
    }
    stop
}

/// Call `pc` with `A = acc` until SP rises above its start: [`Stop::Sp`] where the RTS of the
/// call's own frame did that, [`Stop::Left`] where anything else did ([`returned`]).
///
/// The dummy return is pushed first (`vagrant_moses.cpu.run_to_rts`);
/// `breaks` are checked as [`run_until`] checks them (`run_to_rts_until`).
#[allow(clippy::too_many_arguments)]
pub fn run_to_rts<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    breaks: Option<&Breaks>,
    max_cycles: u64,
    trace: Option<&mut Trace>,
    stopped: S,
) -> Stop {
    let start_sp = cpu.sp as i32;
    bus.entry(cpu.cycles);
    for byte in [0x00, 0x01] {
        bus.write(0x100 | cpu.sp as u16, byte);
        cpu.sp = cpu.sp.wrapping_sub(1);
    }
    cpu.a = acc;
    if B::DEVICES {
        cpu.take_regs(bus.entry_regs());
    }
    cpu.pc = pc;
    let stop = if breaks.is_none() && !B::WATCHES {
        to_rts(cpu, bus, start_sp - 1, max_cycles, trace, stopped)
    } else {
        let mut until = Until {
            sp_above: Some(start_sp - 1),
            max_cycles: Some(max_cycles),
            breaks,
            trace,
            ..Until::default()
        };
        run_until(cpu, bus, &mut until, stopped)
    };
    let stop = match stop {
        Stop::Sp => returned(cpu, start_sp),
        other => other,
    };
    if stop == Stop::Sp {
        bus.leave(cpu.cycles);
    }
    stop
}

/// [`run_until`] with only `sp_above`, `max_cycles` and `trace`, as [`run_to_rts`] sets them
/// when it has no `breaks`, its checks in the same order.
#[inline(always)]
fn to_rts<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    sp_above: i32,
    max_cycles: u64,
    mut trace: Option<&mut Trace>,
    mut stopped: S,
) -> Stop {
    let end = cpu.cycles.saturating_add(max_cycles).saturating_add(1);
    loop {
        if cpu.sp as i32 > sp_above {
            return Stop::Sp;
        }
        if cpu.cycles >= end {
            return Stop::Cycles;
        }
        if let Some(t) = trace.as_deref_mut() {
            t.start(cpu);
        }
        cpu.step(bus);
        if let Some(t) = trace.as_deref_mut() {
            t.end(cpu);
        }
        if stopped() {
            return Stop::Stopped;
        }
    }
}
