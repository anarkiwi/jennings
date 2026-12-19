//! Several CPUs on one timeline: exact integer clocks, shared open-collector lines
//! ([`Wires`]) and catch-up sync ([`System`]). docs/multicpu.md.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::Mutex;

use crate::cpu::{Cpu, CPU_STATE, LINES_STATE};
use crate::device::{DevBus, Machine};
use crate::flat::{FlatMemory, NoHooks};
use crate::timed::{take_u64, Kind, Src};

/// Serial lines `0..LINES`; lines from 32 on are reserved for 8-line ports.
pub const LINES: u32 = 32;

/// Or'd into the line of a device's level read: sample with its core's read jitter.
pub const LEVEL_JITTER: u32 = 1 << 31;

/// The wires as devices reach them through ABI 3 (`jn_wires` in `jennings_device.h`).
///
/// `t` is the calling device's machine cycle; `core` the one `attach` gave it. `level` is 1
/// while the line is high. `drive_port` and `port` are reserved for 8-line ports and null.
/// The fields from `clock` on are present when `size` covers them: `clock` runs the core at
/// `hz` from machine cycle `t` on; `schedule` replaces the core's changes of the lines in
/// `mask` after cycle `from` with `n` changes, `low[i]` held low from cycle `t[i]`; `edge`
/// gives the first cycle after `after` on which the core samples `line` at another level;
/// `gate` holds `out` low for the core while `input` is low and `armed` is 0, or high and it
/// is 1, from cycle `t` on.
#[repr(C)]
pub struct JnWires {
    pub size: u32,
    pub ctx: *mut c_void,
    pub drive: unsafe extern "C" fn(*const JnWires, u32, u32, u32, u64),
    pub level: unsafe extern "C" fn(*const JnWires, u32, u32, u64) -> u32,
    pub drive_port: Option<unsafe extern "C" fn(*const JnWires, u32, u32, u8, u8, u64)>,
    pub port: Option<unsafe extern "C" fn(*const JnWires, u32, u32, u64) -> u8>,
    pub clock: Option<unsafe extern "C" fn(*const JnWires, u32, u64, u64) -> u32>,
    pub schedule: Option<
        unsafe extern "C" fn(*const JnWires, u32, u64, u32, *const u64, *const u32, u32) -> u32,
    >,
    pub edge:
        Option<unsafe extern "C" fn(*const JnWires, u32, u32, u64, *mut u64, *mut u32) -> u32>,
    pub gate: Option<unsafe extern "C" fn(*const JnWires, u32, u32, u32, u32, u64) -> u32>,
}

static LIVE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

fn live_set<R>(f: impl FnOnce(&mut HashSet<usize>) -> R) -> R {
    f(LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new))
}

/// Whether `w` is the [`JnWires`] of a [`Wires`] that still exists.
pub fn live(w: *const JnWires) -> bool {
    live_set(|s| s.contains(&(w as usize)))
}

/// A device's handle on the wires: its core's view of them.
#[derive(Clone, Copy, Debug)]
pub struct Wire {
    pub w: *const JnWires,
    pub core: u32,
}

// SAFETY: the wires are reached from the thread running the system only.
unsafe impl Send for Wire {}

macro_rules! has {
    ($w:expr, $f:ident) => {
        $w.size as usize >= std::mem::offset_of!(JnWires, $f) + std::mem::size_of::<usize>()
            && $w.$f.is_some()
    };
}

impl Wire {
    /// Pull `line` low (`low`) or release it on machine cycle `t`.
    pub fn drive(&self, line: u32, low: bool, t: u64) {
        // SAFETY: a handle `attach` gave, used while its wires exist.
        unsafe { ((*self.w).drive)(self.w, self.core, line, low as u32, t) }
    }

    /// Whether `line` is high on machine cycle `t`.
    pub fn level(&self, line: u32, t: u64) -> bool {
        // SAFETY: as for `drive`.
        unsafe { ((*self.w).level)(self.w, self.core, line, t) != 0 }
    }

    /// Whether `line` is high on machine cycle `t`, sampled with the core's read jitter.
    pub fn level_jittered(&self, line: u32, t: u64) -> bool {
        self.level(line | LEVEL_JITTER, t)
    }

    /// Run the core at `hz` from machine cycle `t` on; false when `hz` is not one of its
    /// clocks, `t` is before its current instruction, or the wires have no clock changes.
    pub fn clock(&self, hz: u64, t: u64) -> bool {
        // SAFETY: as for `drive`; the field is read only when `size` covers it.
        unsafe {
            let w = &*self.w;
            has!(w, clock) && w.clock.is_some_and(|f| f(self.w, self.core, hz, t) != 0)
        }
    }

    /// Replace the core's changes of the lines in `mask` after cycle `from` with `changes`,
    /// `(cycle, lines held low)`; false when the wires cannot schedule.
    pub fn schedule(&self, from: u64, changes: &[(u64, u32)], mask: u32) -> bool {
        let t: Vec<u64> = changes.iter().map(|c| c.0).collect();
        let low: Vec<u32> = changes.iter().map(|c| c.1).collect();
        // SAFETY: as for `clock`; the arrays hold `changes.len()` entries.
        unsafe {
            let w = &*self.w;
            has!(w, schedule)
                && w.schedule.is_some_and(|f| {
                    f(
                        self.w,
                        self.core,
                        from,
                        changes.len() as u32,
                        t.as_ptr(),
                        low.as_ptr(),
                        mask,
                    ) != 0
                })
        }
    }

    /// The first cycle after `after` on which the core samples `line` at another level, and
    /// whether it is then high; None when no such change is known yet.
    pub fn edge(&self, line: u32, after: u64) -> Option<(u64, bool)> {
        let (mut t, mut high) = (0u64, 0u32);
        // SAFETY: as for `clock`; the outputs are locals.
        let found = unsafe {
            let w = &*self.w;
            has!(w, edge)
                && w.edge
                    .is_some_and(|f| f(self.w, self.core, line, after, &mut t, &mut high) != 0)
        };
        found.then_some((t, high != 0))
    }

    /// Hold `out` low while `input` is low and not `armed`, or high and `armed`, from cycle
    /// `t` on; false when the wires have no gates.
    pub fn gate(&self, out: u32, input: u32, armed: bool, t: u64) -> bool {
        // SAFETY: as for `clock`.
        unsafe {
            let w = &*self.w;
            has!(w, gate)
                && w.gate
                    .is_some_and(|f| f(self.w, self.core, out, input, armed as u32, t) != 0)
        }
    }
}

/// A run of a core's cycles at one clock: from CPU cycle `cycle`, on tick `tick`, `k`
/// ticks per cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seg {
    cycle: u64,
    tick: u64,
    k: u64,
}

impl Seg {
    fn at(&self, cycles: u64) -> u64 {
        self.tick
            .saturating_add((cycles - self.cycle).saturating_mul(self.k))
    }
}

/// A CPU and its bus on the system's timeline.
pub trait Core {
    /// The clock in Hz it starts at: one of those [`Wires::with_clocks`] gave it.
    fn hz(&self) -> u64;
    /// The cycle count: where the next instruction starts.
    fn cycles(&self) -> u64;
    /// Run whole instructions while the next starts before cycle `until` and
    /// [`Wires::started`] allows it; the cycle count reached.
    fn run(&mut self, until: u64, wires: &Wires) -> u64;
    /// The core's whole state: CPU, lines, memory and devices.
    fn save(&mut self, out: &mut Vec<u8>);
    fn load(&mut self, state: &[u8]) -> Result<(), &'static str>;
}

/// A [`System::run_until`] in progress: the lines watched, their level at its start (low
/// bits) and the tick it started on.
#[derive(Clone, Copy, Debug)]
struct Watch {
    mask: u32,
    base: u32,
    from: u64,
}

/// Open-collector lines shared by the cores and other sources: each the wired-AND of every
/// source's drive, kept as each source's drives in time so a read sees the level as of its
/// own tick.
pub struct Wires {
    abi: JnWires,
    /// The clocks each core may run at.
    clocks: Vec<Vec<u64>>,
    /// Each core's clock in time: its runs of cycles at one clock, the last in `last`.
    segs: Vec<RefCell<Vec<Seg>>>,
    last: Vec<Cell<Seg>>,
    /// The tick before which a lagger's instructions may start while it catches up, and
    /// the cycle that tick falls on.
    limit: Vec<Cell<u64>>,
    limit_cycle: Vec<Cell<u64>>,
    /// Clock changes so far.
    changes: Cell<u64>,
    /// The CPU cycle each core's current instruction started on.
    start_cycle: Vec<Cell<u64>>,
    /// Each core's machine cycle at its CPU cycle 0.
    offset: Vec<Cell<u64>>,
    /// Where in a cycle each core's devices reach the wires, as a fraction of it.
    access: Vec<Cell<(u64, u64)>>,
    /// Each core's read jitter in ticks and its generator's state.
    jitter: Vec<Cell<(u64, u64)>>,
    /// Every source's drives: the cores', then the others' in the order added.
    src: RefCell<Vec<Src>>,
    /// Each line's rise time, for sources that set none of their own.
    line_rise: RefCell<[u64; LINES as usize]>,
    /// Ticks of drives kept behind the slowest core.
    history: Cell<u64>,
    /// The lines some gate follows.
    gate_inputs: Cell<u32>,
    /// Changes to the drives so far.
    version: Cell<u64>,
    /// Changes to each line's drives and rise times so far.
    line_version: [Cell<u64>; LINES as usize],
    watch: Cell<Option<Watch>>,
    watching: Cell<bool>,
    /// The lines low from one tick up to the next event: `(lo, hi, low)`, until a drive or
    /// a rise time changes.
    low_cache: Cell<(u64, u64, u32)>,
    /// The tick the laggers' next instructions start on, the earliest of them, while they
    /// are set.
    lag_next: Cell<u64>,
    /// The tick the drives were last trimmed to since a load, else 0.
    trimmed: Cell<u64>,
    /// The tick of the first change a [`System::run_until`] in progress has seen, else MAX.
    tau: Cell<u64>,
    /// The tick the laggers catch up to.
    catch_to: Cell<u64>,
    /// The cores after the leader while it runs, as `*mut Box<dyn Core>`, and how many.
    laggers: Cell<Option<(*mut (), usize)>>,
    catching: Cell<bool>,
    /// Ticks per second.
    pub lcm: u64,
}

/// The least ticks between the points drives are trimmed to: each a multiple of it, so what a
/// trim keeps depends on the ticks reached alone.
const TRIM_GRID: u64 = 1 << 16;

/// An empty [`Wires`] low cache.
const NO_LOW: (u64, u64, u32) = (1, 0, 0);

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn splitmix(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (s, z ^ (z >> 31))
}

unsafe extern "C" fn w_drive(w: *const JnWires, core: u32, line: u32, low: u32, t: u64) {
    (*((*w).ctx as *const Wires)).drive(core, line, low != 0, t)
}

unsafe extern "C" fn w_level(w: *const JnWires, core: u32, line: u32, t: u64) -> u32 {
    (*((*w).ctx as *const Wires)).level(core, line, t) as u32
}

unsafe extern "C" fn w_clock(w: *const JnWires, core: u32, hz: u64, t: u64) -> u32 {
    let w = &*((*w).ctx as *const Wires);
    let c = t.wrapping_sub(w.offset[core as usize].get());
    w.set_clock(core, hz, c).is_ok() as u32
}

unsafe extern "C" fn w_schedule(
    w: *const JnWires,
    core: u32,
    from: u64,
    n: u32,
    t: *const u64,
    low: *const u32,
    mask: u32,
) -> u32 {
    let w = &*((*w).ctx as *const Wires);
    let (t, low) = if n == 0 {
        (&[][..], &[][..])
    } else {
        (
            std::slice::from_raw_parts(t, n as usize),
            std::slice::from_raw_parts(low, n as usize),
        )
    };
    let changes: Vec<(u64, u32)> = t.iter().copied().zip(low.iter().copied()).collect();
    w.schedule_cycles(core, from, &changes, mask).is_ok() as u32
}

unsafe extern "C" fn w_edge(
    w: *const JnWires,
    core: u32,
    line: u32,
    after: u64,
    t: *mut u64,
    high: *mut u32,
) -> u32 {
    let w = &*((*w).ctx as *const Wires);
    match w.edge(core, line, after) {
        Some((c, h)) => {
            *t = c;
            *high = h as u32;
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn w_gate(
    w: *const JnWires,
    core: u32,
    out: u32,
    input: u32,
    armed: u32,
    t: u64,
) -> u32 {
    let w = &*((*w).ctx as *const Wires);
    w.gate(core, out, input, armed != 0, t).is_ok() as u32
}

impl Wires {
    /// Wires for cores clocked at `hz`, the first leading.
    pub fn new(hz: &[u64]) -> Result<Box<Self>, &'static str> {
        let clocks: Vec<&[u64]> = hz.iter().map(std::slice::from_ref).collect();
        Self::with_clocks(&clocks)
    }

    /// Wires for cores that may each run at any of its `clocks`, starting at the first;
    /// [`Wires::set_clock`] changes one's clock.
    pub fn with_clocks(clocks: &[&[u64]]) -> Result<Box<Self>, &'static str> {
        if clocks.is_empty() || clocks.iter().any(|c| c.is_empty() || c.contains(&0)) {
            return Err("every core needs a clock");
        }
        let mut lcm = 1u64;
        for &f in clocks.iter().flat_map(|c| c.iter()) {
            lcm = (lcm / gcd(lcm, f))
                .checked_mul(f)
                .ok_or("the clocks' least common multiple overflows")?;
        }
        let n = clocks.len();
        let first = |c: &[u64]| Seg {
            cycle: 0,
            tick: 0,
            k: lcm / c[0],
        };
        let line_rise = [0; LINES as usize];
        let mut w = Box::new(Wires {
            abi: JnWires {
                size: std::mem::size_of::<JnWires>() as u32,
                ctx: std::ptr::null_mut(),
                drive: w_drive,
                level: w_level,
                drive_port: None,
                port: None,
                clock: Some(w_clock),
                schedule: Some(w_schedule),
                edge: Some(w_edge),
                gate: Some(w_gate),
            },
            clocks: clocks.iter().map(|c| c.to_vec()).collect(),
            segs: clocks
                .iter()
                .map(|c| RefCell::new(vec![first(c)]))
                .collect(),
            last: clocks.iter().map(|c| Cell::new(first(c))).collect(),
            limit: (0..n).map(|_| Cell::new(u64::MAX)).collect(),
            limit_cycle: (0..n).map(|_| Cell::new(u64::MAX)).collect(),
            changes: Cell::new(0),
            start_cycle: (0..n).map(|_| Cell::new(0)).collect(),
            offset: (0..n).map(|_| Cell::new(0)).collect(),
            access: (0..n).map(|_| Cell::new((0, 1))).collect(),
            jitter: (0..n).map(|_| Cell::new((0, 0))).collect(),
            src: RefCell::new((0..n).map(|_| Src::new(Kind::Core, &line_rise)).collect()),
            line_rise: RefCell::new(line_rise),
            history: Cell::new(0),
            gate_inputs: Cell::new(0),
            version: Cell::new(0),
            line_version: std::array::from_fn(|_| Cell::new(0)),
            watch: Cell::new(None),
            watching: Cell::new(false),
            low_cache: Cell::new(NO_LOW),
            lag_next: Cell::new(0),
            trimmed: Cell::new(0),
            tau: Cell::new(u64::MAX),
            catch_to: Cell::new(u64::MAX),
            laggers: Cell::new(None),
            catching: Cell::new(false),
            lcm,
        });
        w.abi.ctx = &*w as *const Wires as *mut c_void;
        live_set(|s| s.insert(&w.abi as *const JnWires as usize));
        Ok(w)
    }

    /// The ABI view devices are attached to.
    pub fn abi(&self) -> *const JnWires {
        &self.abi
    }

    pub fn cores(&self) -> usize {
        self.clocks.len()
    }

    /// The sources driving the wires: the cores, then those [`Wires::add_source`] and gates
    /// added.
    pub fn sources(&self) -> usize {
        self.src.borrow().len()
    }

    /// The clocks `core` may run at.
    pub fn clocks(&self, core: usize) -> &[u64] {
        &self.clocks[core]
    }

    /// Ticks per cycle of `core` at its current instruction.
    pub fn ticks_per_cycle(&self, core: usize) -> u64 {
        self.seg(core, self.start_cycle[core].get()).k
    }

    /// `core`'s clock in Hz at its current instruction.
    pub fn hz(&self, core: usize) -> u64 {
        self.lcm / self.ticks_per_cycle(core)
    }

    /// Changes to the drives so far: each line a drive or schedule changes, and each
    /// schedule.
    pub fn version(&self) -> u64 {
        self.version.get()
    }

    /// Changes so far to the drives and rise times of the lines in `mask`, together: it
    /// moves on whenever any of them changes, and only then.
    pub fn version_of(&self, mask: u32) -> u64 {
        let mut m = mask;
        let mut v = 0u64;
        while m != 0 {
            v = v.wrapping_add(self.line_version[m.trailing_zeros() as usize].get());
            m &= m - 1;
        }
        v
    }

    fn seg(&self, core: usize, cycles: u64) -> Seg {
        let last = self.last[core].get();
        if cycles >= last.cycle {
            return last;
        }
        let segs = self.segs[core].borrow();
        *segs
            .iter()
            .rev()
            .find(|g| g.cycle <= cycles)
            .unwrap_or(&segs[0])
    }

    /// The tick `core`'s CPU cycle `cycles` starts on.
    #[inline(always)]
    pub fn tick_of(&self, core: usize, cycles: u64) -> u64 {
        let last = self.last[core].get();
        if cycles >= last.cycle {
            last.at(cycles)
        } else {
            self.seg(core, cycles).at(cycles)
        }
    }

    /// The tick `core`'s devices reach the wires on in its CPU cycle `cycles`.
    #[inline(always)]
    pub fn access_tick(&self, core: usize, cycles: u64) -> u64 {
        let (num, den) = self.access[core].get();
        if num == 0 {
            return self.tick_of(core, cycles);
        }
        let g = self.seg(core, cycles);
        g.at(cycles) + g.k * num / den
    }

    /// The first CPU cycle of `core` starting on or after tick `at`.
    fn cycle_at(&self, core: usize, at: u64) -> u64 {
        let last = self.last[core].get();
        if at >= last.tick {
            return last.cycle + (at - last.tick).div_ceil(last.k);
        }
        let segs = self.segs[core].borrow();
        let g = segs.iter().rev().find(|g| g.tick <= at).unwrap_or(&segs[0]);
        g.cycle + (at.saturating_sub(g.tick)).div_ceil(g.k)
    }

    /// The first CPU cycle of `core` whose access is on or after tick `at`.
    fn access_cycle_at(&self, core: usize, at: u64) -> u64 {
        let c = self.cycle_at(core, at);
        if c > 0 && self.access_tick(core, c - 1) >= at {
            c - 1
        } else {
            c
        }
    }

    /// Run `core` at `hz` from its CPU cycle `cycles` on, replacing any change planned from
    /// there; `cycles` may not be before its current instruction.
    pub fn set_clock(&self, core: u32, hz: u64, cycles: u64) -> Result<(), &'static str> {
        let c = core as usize;
        if !self.clocks.get(c).is_some_and(|f| f.contains(&hz)) {
            return Err("not one of the core's clocks");
        }
        if cycles < self.start_cycle[c].get() {
            return Err("a clock change in the past");
        }
        let mut segs = self.segs[c].borrow_mut();
        let k = self.lcm / hz;
        match segs.iter().rposition(|g| g.cycle < cycles) {
            None => {
                segs.truncate(1);
                segs[0].k = k;
            }
            Some(i) => {
                segs.truncate(i + 1);
                let prev = segs[i];
                if prev.k != k {
                    segs.push(Seg {
                        cycle: cycles,
                        tick: prev.at(cycles),
                        k,
                    });
                }
            }
        }
        self.last[c].set(*segs.last().expect("nonempty"));
        drop(segs);
        self.changes.set(self.changes.get() + 1);
        if c > 0 {
            self.lag_next.set(0);
        }
        if self.limit[c].get() != u64::MAX {
            self.limit_cycle[c].set(self.cycle_at(c, self.limit[c].get()));
        }
        Ok(())
    }

    /// `core`'s devices reach the wires `num / den` of the way through a cycle, at every
    /// clock it may run at.
    pub fn set_access(&self, core: u32, num: u64, den: u64) -> Result<(), &'static str> {
        let c = core as usize;
        let clocks = self.clocks.get(c).ok_or("no such core")?;
        if den == 0 || num >= den {
            return Err("an access point outside the cycle");
        }
        if clocks
            .iter()
            .any(|&f| !((self.lcm / f) * num).is_multiple_of(den))
        {
            return Err("an access point between ticks");
        }
        self.access[c].set((num, den));
        Ok(())
    }

    /// Jitter `core`'s jittered reads by a uniform whole number of ticks in
    /// `-ticks..=ticks`, drawn from a generator seeded with `seed`.
    pub fn set_jitter(&self, core: u32, ticks: u64, seed: u64) -> Result<(), &'static str> {
        let cell = self.jitter.get(core as usize).ok_or("no such core")?;
        cell.set((ticks, seed));
        Ok(())
    }

    /// A released `line` reads low `ticks` more, for every source without its own.
    pub fn set_rise(&self, line: u32, ticks: u64) -> Result<(), &'static str> {
        if line >= LINES {
            return Err("no such line");
        }
        let mut lr = self.line_rise.borrow_mut();
        lr[line as usize] = ticks;
        for s in self.src.borrow_mut().iter_mut() {
            s.refresh(&lr);
        }
        self.low_cache.set(NO_LOW);
        self.bump_lines(1 << line);
        Ok(())
    }

    /// `source`'s own rise time on `line`; None takes the line's.
    pub fn set_rise_for(
        &self,
        source: u32,
        line: u32,
        ticks: Option<u64>,
    ) -> Result<(), &'static str> {
        if line >= LINES {
            return Err("no such line");
        }
        let lr = self.line_rise.borrow();
        let mut src = self.src.borrow_mut();
        let s = src.get_mut(source as usize).ok_or("no such source")?;
        s.own[line as usize] = ticks;
        s.refresh(&lr);
        self.low_cache.set(NO_LOW);
        self.bump_lines(1 << line);
        Ok(())
    }

    /// Keep at least `ticks` of drives behind the slowest core, for [`Wires::edges`].
    pub fn set_history(&self, ticks: u64) {
        self.history.set(ticks);
    }

    /// A source that is not a core, driven by the embedder between runs; its index.
    pub fn add_source(&self) -> u32 {
        let lr = self.line_rise.borrow();
        let mut src = self.src.borrow_mut();
        src.push(Src::new(Kind::Extra, &lr));
        self.low_cache.set(NO_LOW);
        (src.len() - 1) as u32
    }

    /// Attach `m`'s devices as `core`'s, `m` entered: machine cycle `t` is CPU cycle
    /// `t - m.time(0)`.
    pub fn connect(&self, core: u32, m: &mut Machine) {
        self.offset[core as usize].set(m.time(0));
        // SAFETY: the devices are detached before these wires go, or reach them through
        // `live` checks only.
        unsafe { m.attach(&self.abi, core) };
    }

    /// `core`'s instruction starting on its cycle `cycles`: false, and the instruction is not
    /// to run, when a lagger catching up has reached the tick it catches up to, or the
    /// leader the change a [`System::run_until`] waits for.
    #[inline(always)]
    pub fn started(&self, core: u32, cycles: u64) -> bool {
        let c = core as usize;
        if cycles >= self.limit_cycle[c].get() {
            return false;
        }
        if c == 0 && self.watching.get() {
            let s = self.tick_of(0, cycles);
            self.catch_up(s);
            if s >= self.tau.get() {
                return false;
            }
        }
        self.start_cycle[c].set(cycles);
        true
    }

    /// The access tick of `core`'s machine cycle `t`.
    #[inline(always)]
    fn tick(&self, core: u32, t: u64) -> u64 {
        let c = core as usize;
        self.access_tick(c, t.wrapping_sub(self.offset[c].get()))
    }

    /// A change to the drives of the lines in `bits`.
    #[inline(always)]
    fn bump(&self, bits: u32) {
        self.version.set(self.version.get() + 1);
        self.low_cache.set(NO_LOW);
        self.bump_lines(bits);
    }

    #[inline(always)]
    fn bump_lines(&self, bits: u32) {
        let mut m = bits;
        while m != 0 {
            let v = &self.line_version[m.trailing_zeros() as usize];
            v.set(v.get() + 1);
            m &= m - 1;
        }
    }

    /// The lines low as of tick `at`.
    #[inline]
    pub fn low_at(&self, at: u64) -> u32 {
        let (lo, hi, low) = self.low_cache.get();
        if lo <= at && at < hi {
            debug_assert_eq!(low, self.src.borrow().iter().fold(0, |m, s| m | s.held(at)));
            return low;
        }
        self.low_miss(at)
    }

    #[inline(never)]
    fn low_miss(&self, at: u64) -> u32 {
        let src = self.src.borrow();
        let low = src.iter().fold(0, |m, s| m | s.held(at));
        let hi = Self::next_of(&src, u32::MAX, at);
        self.low_cache.set((at, hi, low));
        low
    }

    /// The first tick after `after` on which some source may change a line of `mask`; MAX
    /// when none.
    #[inline]
    fn next_of(src: &[Src], mask: u32, after: u64) -> u64 {
        src.iter()
            .map(|s| s.next_event(mask, after))
            .min()
            .unwrap_or(u64::MAX)
    }

    /// The first tick after `after` on which some source asserts a line or a release's rise
    /// time ends, whether or not the level changes; None when none is known.
    pub fn next_event(&self, after: u64) -> Option<u64> {
        let best = Self::next_of(&self.src.borrow(), u32::MAX, after);
        (best != u64::MAX).then_some(best)
    }

    /// The first tick at or after `from` on which the lines of `w.mask` low differ from
    /// `w.base`.
    fn first_change(&self, w: Watch, from: u64) -> u64 {
        let src = self.src.borrow();
        let low = |at: u64| src.iter().fold(0, |m, s| m | s.held(at)) & w.mask;
        if low(from) != w.base {
            return from;
        }
        let mut t = from;
        loop {
            t = Self::next_of(&src, w.mask, t);
            if t == u64::MAX || low(t) != w.base {
                return t;
            }
        }
    }

    /// `source`'s changes of `line` at or after tick `since`: `(tick, low)`. Changes before
    /// the history kept are gone.
    pub fn edges(&self, source: u32, line: u32, since: u64) -> Vec<(u64, bool)> {
        let src = self.src.borrow();
        match src.get(source as usize) {
            Some(s) if line < LINES => s.edges(1 << line, since),
            _ => Vec::new(),
        }
    }

    /// The first machine cycle of `core` after `after` whose access samples `line` at
    /// another level than the access of `after`, and whether it is high then.
    pub fn edge(&self, core: u32, line: u32, after: u64) -> Option<(u64, bool)> {
        if line >= LINES {
            return None;
        }
        if core == 0 {
            self.catch_up(self.tick_of(0, self.start_cycle[0].get()));
        }
        let c = core as usize;
        let off = self.offset[c].get();
        let bit = 1u32 << line;
        let src = self.src.borrow();
        let low = |at: u64| src.iter().fold(0, |m, s| m | s.held(at)) & bit;
        let from = self.tick(core, after);
        let base = low(from);
        let mut seen = from;
        loop {
            let t = Self::next_of(&src, bit, seen);
            if t == u64::MAX {
                return None;
            }
            let cycle = self.access_cycle_at(c, t);
            seen = self.access_tick(c, cycle);
            let now = low(seen);
            if now != base {
                return Some((cycle.wrapping_add(off), now == 0));
            }
        }
    }

    /// Run the laggers through every instruction that starts before tick `s` and before
    /// the change a [`System::run_until`] waits for, in start order.
    fn catch_up(&self, s: u64) {
        let Some((cores, n)) = self.laggers.get() else {
            return;
        };
        if self.catching.get() || s.min(self.tau.get()) <= self.lag_next.get() {
            return;
        }
        // SAFETY: `System::run` set these to its cores after the leader, which it does not
        // touch while the leader runs, and cleared them after.
        let cores = unsafe { std::slice::from_raw_parts_mut(cores as *mut Box<dyn Core>, n) };
        self.catching.set(true);
        self.catch_to.set(s);
        if n == 1 {
            loop {
                let bound = s.min(self.tau.get());
                let until = self.cycle_at(1, bound);
                if cores[0].cycles() >= until {
                    break;
                }
                self.limit[1].set(bound);
                self.limit_cycle[1].set(until);
                let changes = self.changes.get();
                cores[0].run(until, self);
                if self.changes.get() == changes {
                    break;
                }
            }
            self.limit[1].set(u64::MAX);
            self.limit_cycle[1].set(u64::MAX);
        } else {
            loop {
                let bound = s.min(self.tau.get());
                let next = cores
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (self.tick_of(i + 1, c.cycles()), i))
                    .filter(|&(at, _)| at < bound)
                    .min();
                let Some((_, i)) = next else { break };
                let c = cores[i].cycles();
                cores[i].run(c + 1, self);
            }
        }
        self.catch_to.set(u64::MAX);
        self.catching.set(false);
        self.lag_next.set(self.lagger_tick(cores));
    }

    /// The tick the earliest of `cores`, the laggers, starts its next instruction on.
    fn lagger_tick(&self, cores: &[Box<dyn Core + '_>]) -> u64 {
        cores
            .iter()
            .enumerate()
            .map(|(i, c)| self.tick_of(i + 1, c.cycles()))
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Set the cores after the leader as the laggers, `n` of them from `base`, or none.
    fn set_laggers(&self, laggers: Option<(*mut (), usize)>) {
        self.laggers.set(laggers);
        self.lag_next.set(match laggers {
            // SAFETY: as in `catch_up`.
            Some((p, n)) => self
                .lagger_tick(unsafe { std::slice::from_raw_parts(p as *const Box<dyn Core>, n) }),
            None => 0,
        });
    }

    /// After the drives of the lines in `bits` changed: rebuild the gates that follow them
    /// and look again for the change a [`System::run_until`] waits for.
    fn changed(&self, bits: u32, at: Option<u64>) {
        let mut bits = bits;
        if bits & self.gate_inputs.get() != 0 {
            bits |= self.rebuild_gates(bits);
        }
        let Some(w) = self.watch.get() else { return };
        if bits & w.mask == 0 {
            return;
        }
        let from = at.map_or(w.from, |a| a.max(w.from));
        if self.tau.get() < from {
            return;
        }
        let tau = self.first_change(w, from);
        debug_assert_eq!(tau, self.first_change(w, w.from));
        if tau == self.tau.get() {
            return;
        }
        self.tau.set(tau);
        if self.catching.get() {
            let to = self.catch_to.get().min(tau);
            for c in 1..self.cores() {
                if self.limit[c].get() != u64::MAX {
                    self.limit[c].set(to);
                    self.limit_cycle[c].set(self.cycle_at(c, to));
                }
            }
            self.changes.set(self.changes.get() + 1);
        }
    }

    /// Rebuild every gate following a line of `bits`; the lines they drive.
    fn rebuild_gates(&self, bits: u32) -> u32 {
        let mut src = self.src.borrow_mut();
        let mut outs = 0;
        for g in 0..src.len() {
            let Kind::Gate {
                out, input, armed, ..
            } = &src[g].kind
            else {
                continue;
            };
            let (out, ib) = (1u32 << *out, 1u32 << *input);
            if bits & ib == 0 {
                continue;
            }
            let armed = armed.clone();
            let t0 = src[g].log[0].0;
            let inputs: Vec<&Src> = src
                .iter()
                .filter(|s| !matches!(s.kind, Kind::Gate { .. }))
                .collect();
            let mut ticks = vec![t0];
            for s in &inputs {
                s.events(ib, |t| {
                    if t > t0 {
                        ticks.push(t)
                    }
                });
            }
            ticks.extend(armed.iter().map(|a| a.0).filter(|&t| t > t0));
            ticks.sort_unstable();
            ticks.dedup();
            let mut log: Vec<(u64, u32)> = Vec::with_capacity(ticks.len() + 1);
            log.push((t0, 0));
            for t in ticks {
                let input_low = inputs.iter().any(|s| s.held(t) & ib != 0);
                let i = armed.partition_point(|a| a.0 <= t);
                let on = i > 0 && armed[i - 1].1;
                let m = if input_low != on { out } else { 0 };
                if log.last().is_none_or(|p| p.1 != m) {
                    log.push((t, m));
                }
            }
            if src[g].log != log {
                src[g].log = log;
                self.bump(out);
                outs |= out;
            }
        }
        outs
    }

    /// Pull `line` low or release it, for `core`'s device on its machine cycle `t`.
    pub fn drive(&self, core: u32, line: u32, low: bool, t: u64) {
        if line >= LINES {
            return;
        }
        if core == 0 {
            self.catch_up(self.tick_of(0, self.start_cycle[0].get()));
        }
        let at = self.tick(core, t);
        self.put(core as usize, line, low, at);
    }

    #[inline(always)]
    fn put(&self, s: usize, line: u32, low: bool, at: u64) {
        let bit = 1u32 << line;
        if self.src.borrow_mut()[s].put(bit, low, at) {
            self.bump(bit);
            if self.watching.get() || self.gate_inputs.get() & bit != 0 {
                self.changed(bit, Some(at));
            }
        }
    }

    /// Pull `line` low or release it from tick `at` on, for `source`, not a gate, between
    /// runs.
    pub fn drive_source(
        &self,
        source: u32,
        line: u32,
        low: bool,
        at: u64,
    ) -> Result<(), &'static str> {
        if line >= LINES {
            return Err("no such line");
        }
        self.drivable(source)?;
        self.put(source as usize, line, low, at);
        Ok(())
    }

    fn drivable(&self, source: u32) -> Result<(), &'static str> {
        match self.src.borrow().get(source as usize) {
            None => Err("no such source"),
            Some(s) if matches!(s.kind, Kind::Gate { .. }) => Err("a gate follows its line"),
            Some(_) => Ok(()),
        }
    }

    /// Replace `source`'s changes of the lines in `mask` after tick `after` (every change
    /// when None) with `changes`, `(tick, lines held low)`, each no earlier than the last
    /// change of its line.
    pub fn schedule(
        &self,
        source: u32,
        after: Option<u64>,
        changes: &[(u64, u32)],
        mask: u32,
    ) -> Result<(), &'static str> {
        self.drivable(source)?;
        let s = source as usize;
        let mut bits = 0;
        {
            let mut src = self.src.borrow_mut();
            let before = src[s].log.clone();
            src[s].pop(mask, after);
            if src[s].log != before {
                bits |= mask;
            }
            for &(at, low) in changes {
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros();
                    let bit = 1 << l;
                    if src[s].put(bit, low & bit != 0, at) {
                        self.bump(bit);
                        bits |= bit;
                    }
                    m &= m - 1;
                }
            }
        }
        self.bump(bits);
        if bits != 0 {
            self.changed(bits, None);
        }
        Ok(())
    }

    /// [`Wires::schedule`] for `core`'s device, in its machine cycles.
    pub fn schedule_cycles(
        &self,
        core: u32,
        from: u64,
        changes: &[(u64, u32)],
        mask: u32,
    ) -> Result<(), &'static str> {
        if core as usize >= self.cores() {
            return Err("no such core");
        }
        if core == 0 {
            self.catch_up(self.tick_of(0, self.start_cycle[0].get()));
        }
        let ticks: Vec<(u64, u32)> = changes
            .iter()
            .map(|&(t, low)| (self.tick(core, t), low))
            .collect();
        self.schedule(core, Some(self.tick(core, from)), &ticks, mask)
    }

    /// Hold `out` low for `core` while `input` is low and not `armed`, or high and
    /// `armed`, from its machine cycle `t` on, as of the input's every change.
    pub fn gate(
        &self,
        core: u32,
        out: u32,
        input: u32,
        armed: bool,
        t: u64,
    ) -> Result<(), &'static str> {
        if out >= LINES || input >= LINES || out == input {
            return Err("a gate needs two lines");
        }
        if core as usize >= self.cores() {
            return Err("no such core");
        }
        if core == 0 {
            self.catch_up(self.tick_of(0, self.start_cycle[0].get()));
        }
        let at = self.tick(core, t);
        {
            let lr = self.line_rise.borrow();
            let mut src = self.src.borrow_mut();
            let found = src.iter().position(|s| {
                matches!(&s.kind, Kind::Gate { core: c, out: o, input: i, .. }
                    if (*c, *o, *i) == (core, out, input))
            });
            let g = match found {
                Some(g) => g,
                None => {
                    let mut g = Src::new(
                        Kind::Gate {
                            core,
                            out,
                            input,
                            armed: vec![(at, false)],
                        },
                        &lr,
                    );
                    g.log[0].0 = at;
                    src.push(g);
                    src.len() - 1
                }
            };
            let Kind::Gate { armed: log, .. } = &mut src[g].kind else {
                unreachable!("a gate")
            };
            let last = *log.last().expect("nonempty");
            if last.1 != armed {
                log.push((at.max(last.0), armed));
            }
        }
        self.gate_inputs.set(self.gate_inputs.get() | 1 << input);
        self.changed(1 << input, None);
        Ok(())
    }

    /// Whether `line` is high for `core`'s device on its machine cycle `t`; `line` with
    /// [`LEVEL_JITTER`] samples with the core's read jitter.
    pub fn level(&self, core: u32, line: u32, t: u64) -> bool {
        if core == 0 {
            self.catch_up(self.tick_of(0, self.start_cycle[0].get()));
        }
        let jitter = line & LEVEL_JITTER != 0;
        let line = line & !LEVEL_JITTER;
        if line >= LINES {
            return true;
        }
        let mut at = self.tick(core, t);
        if jitter {
            let cell = &self.jitter[core as usize];
            let (ticks, state) = cell.get();
            if ticks > 0 {
                let (state, r) = splitmix(state);
                cell.set((ticks, state));
                let d = r % (2 * ticks + 1);
                at = (at + d).saturating_sub(ticks);
            }
        }
        self.low_at(at) >> line & 1 == 0
    }

    /// Ticks of drives no read can need any more behind the slowest core.
    fn keep(&self) -> u64 {
        let rise = self
            .src
            .borrow()
            .iter()
            .map(|s| s.max_rise)
            .max()
            .unwrap_or(0);
        let jitter = self.jitter.iter().map(|j| j.get().0).max().unwrap_or(0);
        self.history.get().max(rise + jitter)
    }

    /// Forget drives and clocks no core can reach any more: those before `at` but the last.
    fn trim(&self, at: u64) {
        let keep = self.keep();
        let grid = keep.max(TRIM_GRID);
        let cut = at.saturating_sub(keep) / grid * grid;
        if cut <= self.trimmed.get() {
            return;
        }
        self.trimmed.set(cut);
        for s in self.src.borrow_mut().iter_mut() {
            s.trim(cut);
        }
        for segs in &self.segs {
            let mut segs = segs.borrow_mut();
            let keep = segs.iter().rposition(|g| g.tick <= cut).unwrap_or(0);
            segs.drain(..keep);
        }
    }

    /// The wires' state alone: every source's drives, the clocks, access points, jitter,
    /// rise times and history, for [`Wires::load`] into wires of the same cores and clocks.
    pub fn save(&self) -> Vec<u8> {
        let mut out = STATE_VERSION.to_le_bytes().to_vec();
        out.extend((self.cores() as u64).to_le_bytes());
        self.save_into(&mut out);
        out
    }

    /// Restore a [`Wires::save`] of wires of the same cores and clocks, between runs; on an
    /// error nothing changes.
    pub fn load(&self, state: &[u8]) -> Result<(), &'static str> {
        if state.len() < 4 || state[..4] != STATE_VERSION.to_le_bytes() {
            return Err("a wires state of another version");
        }
        let mut s = &state[4..];
        if take_u64(&mut s)? != self.cores() as u64 {
            return Err("a wires state of other cores");
        }
        self.load_from(&mut s, true)
    }

    /// The tick before which no read from tick `at` on can reach: `at` less the history
    /// kept, or the longest rise time and read jitter when they are longer.
    pub fn horizon(&self, at: u64) -> u64 {
        at.saturating_sub(self.keep())
    }

    /// [`Wires::save`] as if the drives and clocks were trimmed at [`Wires::horizon`]`(at)`:
    /// the same bytes for wires that agree from there on, however much history each kept.
    /// `at` is no earlier than the slowest core's next instruction. [`Wires::load`] takes it.
    pub fn save_canonical(&self, at: u64) -> Vec<u8> {
        let mut out = STATE_VERSION.to_le_bytes().to_vec();
        out.extend((self.cores() as u64).to_le_bytes());
        self.save_cut(&mut out, Some(self.horizon(at)));
        out
    }

    fn save_into(&self, out: &mut Vec<u8>) {
        self.save_cut(out, None);
    }

    fn save_cut(&self, out: &mut Vec<u8>, cut: Option<u64>) {
        for c in 0..self.cores() {
            out.extend(self.start_cycle[c].get().to_le_bytes());
            let segs = self.segs[c].borrow();
            let from = cut.map_or(0, |t| segs.iter().rposition(|g| g.tick <= t).unwrap_or(0));
            let segs = &segs[from..];
            out.extend((segs.len() as u64).to_le_bytes());
            for g in segs.iter() {
                for v in [g.cycle, g.tick, g.k] {
                    out.extend(v.to_le_bytes());
                }
            }
            out.extend(self.offset[c].get().to_le_bytes());
            let (num, den) = self.access[c].get();
            let (ticks, state) = self.jitter[c].get();
            for v in [num, den, ticks, state] {
                out.extend(v.to_le_bytes());
            }
        }
        for r in *self.line_rise.borrow() {
            out.extend(r.to_le_bytes());
        }
        out.extend(self.history.get().to_le_bytes());
        let src = self.src.borrow();
        out.extend((src.len() as u64).to_le_bytes());
        for s in src.iter() {
            match cut {
                Some(t) => s.cut(t).save(out),
                None => s.save(out),
            }
        }
    }

    /// Read wires state from `s`, applying it only when all of it reads (and, with `whole`,
    /// nothing is left after it).
    fn load_from(&self, s: &mut &[u8], whole: bool) -> Result<(), &'static str> {
        let mut cores = Vec::new();
        for c in 0..self.cores() {
            let start = take_u64(s)?;
            let n = take_u64(s)? as usize;
            if n == 0 || n > s.len() / 24 {
                return Err("a clock log cut short");
            }
            let mut segs = Vec::with_capacity(n);
            for _ in 0..n {
                let g = Seg {
                    cycle: take_u64(s)?,
                    tick: take_u64(s)?,
                    k: take_u64(s)?,
                };
                if !self.clocks[c].iter().any(|&f| f * g.k == self.lcm) {
                    return Err("a clock the core does not have");
                }
                segs.push(g);
            }
            let offset = take_u64(s)?;
            let (num, den) = (take_u64(s)?, take_u64(s)?);
            let jitter = (take_u64(s)?, take_u64(s)?);
            if den == 0 || num >= den {
                return Err("an access point outside the cycle");
            }
            cores.push((start, segs, offset, (num, den), jitter));
        }
        let mut line_rise = [0u64; LINES as usize];
        for r in line_rise.iter_mut() {
            *r = take_u64(s)?;
        }
        let history = take_u64(s)?;
        let n = take_u64(s)? as usize;
        if n < self.cores() || n > s.len() {
            return Err("a system state of other sources");
        }
        let mut src = Vec::with_capacity(n);
        let mut inputs = 0;
        for i in 0..n {
            let x = Src::load(s, &line_rise)?;
            match &x.kind {
                Kind::Core if i >= self.cores() => return Err("a system state of other sources"),
                Kind::Gate { core, input, .. } => {
                    if *core as usize >= self.cores() {
                        return Err("a gate on no core");
                    }
                    inputs |= 1 << input;
                }
                Kind::Extra if i < self.cores() => return Err("a system state of other sources"),
                _ => {}
            }
            src.push(x);
        }
        if whole && !s.is_empty() {
            return Err("a wires state with bytes left over");
        }
        for (c, (start, segs, offset, access, jitter)) in cores.into_iter().enumerate() {
            self.start_cycle[c].set(start);
            self.last[c].set(*segs.last().expect("nonempty"));
            *self.segs[c].borrow_mut() = segs;
            self.offset[c].set(offset);
            self.access[c].set(access);
            self.jitter[c].set(jitter);
        }
        *self.line_rise.borrow_mut() = line_rise;
        self.history.set(history);
        self.gate_inputs.set(inputs);
        *self.src.borrow_mut() = src;
        self.trimmed.set(0);
        self.bump(u32::MAX);
        Ok(())
    }
}

impl Drop for Wires {
    fn drop(&mut self) {
        live_set(|s| s.remove(&(&self.abi as *const JnWires as usize)));
    }
}

/// A jennings [`Cpu`] on a [`FlatMemory`], with a [`Machine`]'s devices if any, as a
/// [`Core`].
pub struct CpuCore<'a> {
    pub cpu: &'a mut Cpu,
    pub mem: &'a FlatMemory,
    pub machine: Option<&'a mut Machine>,
    pub hz: u64,
    pub index: u32,
}

impl Core for CpuCore<'_> {
    fn hz(&self) -> u64 {
        self.hz
    }

    fn cycles(&self) -> u64 {
        self.cpu.cycles
    }

    fn run(&mut self, until: u64, wires: &Wires) -> u64 {
        let mut hooks = NoHooks;
        let mut bus = self.mem.bus(&mut hooks);
        let (cpu, i) = (&mut *self.cpu, self.index);
        match self.machine.as_deref_mut() {
            Some(m) => {
                let mut dev = DevBus::new(&mut bus, m);
                while cpu.cycles < until && wires.started(i, cpu.cycles) {
                    cpu.step(&mut dev);
                }
            }
            None => {
                while cpu.cycles < until && wires.started(i, cpu.cycles) {
                    cpu.step(&mut bus);
                }
            }
        }
        cpu.cycles
    }

    fn save(&mut self, out: &mut Vec<u8>) {
        out.extend(self.cpu.save_state());
        out.extend(self.cpu.save_lines());
        let mem = self.mem.save_state();
        out.extend((mem.len() as u64).to_le_bytes());
        out.extend(mem);
        if let Some(m) = self.machine.as_deref_mut() {
            out.extend(m.save());
        }
    }

    fn load(&mut self, state: &[u8]) -> Result<(), &'static str> {
        let head = CPU_STATE + LINES_STATE;
        if state.len() < head + 8 {
            return Err("a core state cut short");
        }
        let mut cpu = self.cpu.clone();
        cpu.load_state(&state[..CPU_STATE])?;
        cpu.load_lines(&state[CPU_STATE..head])?;
        let mut rest = &state[head..];
        let n = take_u64(&mut rest)? as usize;
        if rest.len() < n {
            return Err("a core state cut short");
        }
        let (mem, dev) = rest.split_at(n);
        let fits = match self.machine.as_deref_mut() {
            Some(m) => dev.len() == m.save().len(),
            None => dev.is_empty(),
        };
        if !fits {
            return Err("a machine state of another layout");
        }
        self.mem.load_state(mem)?;
        if let Some(m) = self.machine.as_deref_mut() {
            m.load(dev);
        }
        *self.cpu = cpu;
        Ok(())
    }
}

/// Cores on one timeline, the first leading: the others run only to catch up with it,
/// when its devices touch the wires and at the end of each quantum of its cycles.
pub struct System<'a> {
    pub wires: &'a Wires,
    cores: Vec<Box<dyn Core + 'a>>,
    /// Leader cycles between catch-ups that happen whatever the wires see.
    pub quantum: u64,
}

const STATE_VERSION: u32 = 3;

impl<'a> System<'a> {
    /// The system of `cores` on `wires` (made for their clocks, in order).
    pub fn new(
        wires: &'a Wires,
        cores: Vec<Box<dyn Core + 'a>>,
        quantum: u64,
    ) -> Result<Self, &'static str> {
        if quantum == 0 {
            return Err("the quantum must be positive");
        }
        if cores.len() != wires.cores()
            || cores
                .iter()
                .enumerate()
                .any(|(i, c)| !wires.clocks[i].contains(&c.hz()))
        {
            return Err("wires made for other clocks");
        }
        Ok(System {
            wires,
            cores,
            quantum,
        })
    }

    pub fn core(&self, i: usize) -> &dyn Core {
        &*self.cores[i]
    }

    /// The tick the leader's next instruction starts on.
    pub fn now(&self) -> u64 {
        self.wires.tick_of(0, self.cores[0].cycles())
    }

    /// Run the leader `cycles` more cycles, to the first instruction boundary at or past
    /// them, and the others to the same tick.
    pub fn run(&mut self, cycles: u64) {
        let end = self.cores[0].cycles() + cycles;
        let n = self.cores.len();
        let base = self.cores.as_mut_ptr();
        // SAFETY: the laggers are the boxes after the leader, reached only through `wires`
        // while the leader runs here; the pointer is cleared before this returns. The `'a`
        // borrows they hold outlive the call.
        let laggers = unsafe { base.add(1) } as *mut ();
        self.wires.set_laggers((n > 1).then_some((laggers, n - 1)));
        loop {
            let leader = unsafe { &mut *base };
            let c = leader.cycles();
            if c >= end {
                break;
            }
            let q = ((c / self.quantum + 1) * self.quantum).min(end);
            leader.run(q, self.wires);
            let s = self.wires.tick_of(0, leader.cycles());
            self.wires.started(0, leader.cycles());
            self.wires.catch_up(s);
            let low = (1..n)
                .map(|i| self.wires.tick_of(i, unsafe { &*base.add(i) }.cycles()))
                .fold(s, u64::min);
            self.wires.trim(low);
        }
        self.wires.set_laggers(None);
    }

    /// Run until the level of a line in `mask` differs from its level now, or to tick
    /// `limit`: the tick of the change, or None at the limit. The leader stops at its first
    /// instruction boundary at or after it, the others before their first instruction
    /// starting there. A release reads low until its rise time has passed.
    pub fn run_until(&mut self, mask: u32, limit: u64) -> Option<u64> {
        let w = self.wires;
        let from = self.now();
        let n = self.cores.len();
        let base = self.cores.as_mut_ptr();
        // SAFETY: as in `run`.
        let laggers = unsafe { base.add(1) } as *mut ();
        w.set_laggers((n > 1).then_some((laggers, n - 1)));
        w.catch_up(from);
        let watch = Watch {
            mask,
            base: w.low_at(from) & mask,
            from,
        };
        w.watch.set(Some(watch));
        w.watching.set(true);
        w.tau.set(w.first_change(watch, from));
        w.limit[0].set(limit);
        w.limit_cycle[0].set(w.cycle_at(0, limit));
        loop {
            let leader = unsafe { &mut *base };
            let c = leader.cycles();
            let s = w.tick_of(0, c);
            if s >= w.tau.get() || s >= limit {
                break;
            }
            let q = (c / self.quantum + 1) * self.quantum;
            leader.run(q, w);
            let c = leader.cycles();
            w.start_cycle[0].set(c);
            let s = w.tick_of(0, c);
            w.catch_up(s);
            let low = (1..n)
                .map(|i| w.tick_of(i, unsafe { &*base.add(i) }.cycles()))
                .fold(s.min(from), u64::min);
            w.trim(low);
        }
        let tau = w.tau.get();
        w.watch.set(None);
        w.watching.set(false);
        w.tau.set(u64::MAX);
        w.limit[0].set(u64::MAX);
        w.limit_cycle[0].set(u64::MAX);
        w.set_laggers(None);
        (tau <= limit).then_some(tau)
    }

    /// The whole system's state: each core's, then the wires'.
    pub fn save(&mut self) -> Vec<u8> {
        let mut out = STATE_VERSION.to_le_bytes().to_vec();
        out.extend((self.cores.len() as u64).to_le_bytes());
        for (i, c) in self.cores.iter_mut().enumerate() {
            let mut s = Vec::new();
            c.save(&mut s);
            out.extend((self.wires.clocks[i].len() as u64).to_le_bytes());
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s);
        }
        self.wires.save_into(&mut out);
        out
    }

    /// Restore a [`System::save`] of a system of the same cores.
    pub fn load(&mut self, state: &[u8]) -> Result<(), &'static str> {
        if state.len() < 4 || state[..4] != STATE_VERSION.to_le_bytes() {
            return Err("a system state of another version");
        }
        let mut s = &state[4..];
        if take_u64(&mut s)? != self.cores.len() as u64 {
            return Err("a system state of other cores");
        }
        let mut parts = Vec::new();
        for clocks in &self.wires.clocks {
            if take_u64(&mut s)? != clocks.len() as u64 {
                return Err("a system state of other clocks");
            }
            let n = take_u64(&mut s)? as usize;
            if s.len() < n {
                return Err("a system state cut short");
            }
            let (p, rest) = s.split_at(n);
            parts.push(p);
            s = rest;
        }
        for (c, p) in self.cores.iter_mut().zip(parts) {
            c.load(p)?;
        }
        self.wires.load_from(&mut s, false)?;
        if !s.is_empty() {
            return Err("a system state with bytes left over");
        }
        Ok(())
    }
}
