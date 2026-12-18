//! Several CPUs on one timeline: exact integer clocks, shared open-collector lines
//! ([`Wires`]) and catch-up sync ([`System`]). docs/multicpu.md.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::Mutex;

use crate::cpu::{Cpu, CPU_STATE, LINES_STATE};
use crate::device::{DevBus, Machine};
use crate::flat::{FlatMemory, NoHooks};

/// Serial lines `0..LINES`; lines from 32 on are reserved for 8-line ports.
pub const LINES: u32 = 32;

/// The wires as devices reach them through ABI 3 (`jn_wires` in `jennings_device.h`).
///
/// `t` is the calling device's machine cycle; `core` the one `attach` gave it. `level` is 1
/// while the line is high. `drive_port` and `port` are reserved for 8-line ports and null.
#[repr(C)]
pub struct JnWires {
    pub size: u32,
    pub ctx: *mut c_void,
    pub drive: unsafe extern "C" fn(*const JnWires, u32, u32, u32, u64),
    pub level: unsafe extern "C" fn(*const JnWires, u32, u32, u64) -> u32,
    pub drive_port: Option<unsafe extern "C" fn(*const JnWires, u32, u32, u8, u8, u64)>,
    pub port: Option<unsafe extern "C" fn(*const JnWires, u32, u32, u64) -> u8>,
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
}

/// A CPU and its bus on the system's timeline.
pub trait Core {
    /// The clock in Hz.
    fn hz(&self) -> u64;
    /// The cycle count: where the next instruction starts.
    fn cycles(&self) -> u64;
    /// Run whole instructions while the next starts before cycle `until`, telling `wires`
    /// each one's start ([`Wires::started`]); the cycle count reached.
    fn run(&mut self, until: u64, wires: &Wires) -> u64;
    /// The core's whole state: CPU, lines, memory and devices.
    fn save(&mut self, out: &mut Vec<u8>);
    fn load(&mut self, state: &[u8]) -> Result<(), &'static str>;
}

/// Open-collector lines shared by the cores: each the wired-AND of every core's drive,
/// kept as each core's drives in time so a read sees the level as of its own tick.
pub struct Wires {
    abi: JnWires,
    /// Ticks per cycle of each core.
    k: Vec<u64>,
    /// Each core's machine cycle at its CPU cycle 0.
    offset: Vec<Cell<u64>>,
    /// The tick each core's current instruction started on.
    start: Vec<Cell<u64>>,
    /// Each core's drives from that tick on, in time order: `(tick, lines held low)`.
    log: Vec<RefCell<Vec<(u64, u32)>>>,
    /// The cores after the leader while it runs, as `*mut Box<dyn Core>`, and how many.
    laggers: Cell<Option<(*mut (), usize)>>,
    catching: Cell<bool>,
    /// Ticks per second.
    pub lcm: u64,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

unsafe extern "C" fn w_drive(w: *const JnWires, core: u32, line: u32, low: u32, t: u64) {
    (*((*w).ctx as *const Wires)).drive(core, line, low != 0, t)
}

unsafe extern "C" fn w_level(w: *const JnWires, core: u32, line: u32, t: u64) -> u32 {
    (*((*w).ctx as *const Wires)).level(core, line, t) as u32
}

impl Wires {
    /// Wires for cores clocked at `hz`, the first leading.
    pub fn new(hz: &[u64]) -> Result<Box<Self>, &'static str> {
        if hz.is_empty() || hz.contains(&0) {
            return Err("every core needs a clock");
        }
        let mut lcm = 1u64;
        for &f in hz {
            lcm = (lcm / gcd(lcm, f))
                .checked_mul(f)
                .ok_or("the clocks' least common multiple overflows")?;
        }
        let n = hz.len();
        let mut w = Box::new(Wires {
            abi: JnWires {
                size: std::mem::size_of::<JnWires>() as u32,
                ctx: std::ptr::null_mut(),
                drive: w_drive,
                level: w_level,
                drive_port: None,
                port: None,
            },
            k: hz.iter().map(|&f| lcm / f).collect(),
            offset: (0..n).map(|_| Cell::new(0)).collect(),
            start: (0..n).map(|_| Cell::new(0)).collect(),
            log: (0..n).map(|_| RefCell::new(vec![(0, 0)])).collect(),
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
        self.k.len()
    }

    /// Ticks per cycle of `core`.
    pub fn ticks_per_cycle(&self, core: usize) -> u64 {
        self.k[core]
    }

    /// Attach `m`'s devices as `core`'s, `m` entered: machine cycle `t` is CPU cycle
    /// `t - m.time(0)`.
    pub fn connect(&self, core: u32, m: &mut Machine) {
        self.offset[core as usize].set(m.time(0));
        // SAFETY: the devices are detached before these wires go, or reach them through
        // `live` checks only.
        unsafe { m.attach(&self.abi, core) };
    }

    /// `core`'s instruction starting on its cycle `cycles`.
    #[inline(always)]
    pub fn started(&self, core: u32, cycles: u64) {
        self.start[core as usize].set(cycles * self.k[core as usize]);
    }

    fn tick(&self, core: u32, t: u64) -> u64 {
        let c = core as usize;
        t.wrapping_sub(self.offset[c].get()) * self.k[c]
    }

    /// `core`'s drives as of tick `at`.
    fn held(&self, core: usize, at: u64) -> u32 {
        let log = self.log[core].borrow();
        log.iter()
            .rev()
            .find(|e| e.0 <= at)
            .map_or(log[0].1, |e| e.1)
    }

    /// The lines low as of tick `at`.
    pub fn low_at(&self, at: u64) -> u32 {
        (0..self.cores()).fold(0, |m, c| m | self.held(c, at))
    }

    /// Run the laggers through every instruction that starts before tick `s`, in start
    /// order.
    fn catch_up(&self, s: u64) {
        let Some((cores, n)) = self.laggers.get() else {
            return;
        };
        if self.catching.replace(true) {
            return;
        }
        // SAFETY: `System::run` set these to its cores after the leader, which it does not
        // touch while the leader runs, and cleared them after.
        let cores = unsafe { std::slice::from_raw_parts_mut(cores as *mut Box<dyn Core>, n) };
        if n == 1 {
            let until = s.div_ceil(self.k[1]);
            if cores[0].cycles() < until {
                cores[0].run(until, self);
            }
        } else {
            loop {
                let next = cores
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c.cycles() * self.k[i + 1], i))
                    .filter(|&(at, _)| at < s)
                    .min();
                let Some((_, i)) = next else { break };
                let c = cores[i].cycles();
                cores[i].run(c + 1, self);
            }
        }
        self.catching.set(false);
    }

    /// Pull `line` low or release it, for `core`'s device on its machine cycle `t`.
    pub fn drive(&self, core: u32, line: u32, low: bool, t: u64) {
        if line >= LINES {
            return;
        }
        if core == 0 {
            self.catch_up(self.start[0].get());
        }
        let at = self.tick(core, t);
        let mut log = self.log[core as usize].borrow_mut();
        let last = *log.last().expect("a log starts with an entry");
        let bit = 1u32 << line;
        let held = if low { last.1 | bit } else { last.1 & !bit };
        if held == last.1 {
            return;
        }
        if last.0 == at && log.len() > 1 {
            log.last_mut().expect("nonempty").1 = held;
        } else {
            log.push((at.max(last.0), held));
        }
    }

    /// Whether `line` is high for `core`'s device on its machine cycle `t`.
    pub fn level(&self, core: u32, line: u32, t: u64) -> bool {
        if core == 0 {
            self.catch_up(self.start[0].get());
        }
        line >= LINES || self.low_at(self.tick(core, t)) >> line & 1 == 0
    }

    /// Forget drives no core can read any more: those before `at` but the last.
    fn trim(&self, at: u64) {
        for log in &self.log {
            let mut log = log.borrow_mut();
            let keep = log.iter().rposition(|e| e.0 <= at).unwrap_or(0);
            log.drain(..keep);
        }
    }

    fn save(&self, out: &mut Vec<u8>) {
        for (c, log) in self.log.iter().enumerate() {
            out.extend(self.offset[c].get().to_le_bytes());
            let log = log.borrow();
            out.extend((log.len() as u64).to_le_bytes());
            for &(at, held) in log.iter() {
                out.extend(at.to_le_bytes());
                out.extend(held.to_le_bytes());
            }
        }
    }

    fn load(&self, s: &mut &[u8]) -> Result<(), &'static str> {
        for c in 0..self.cores() {
            self.offset[c].set(take_u64(s)?);
            let n = take_u64(s)? as usize;
            if n == 0 || n > s.len() / 12 {
                return Err("a wire log cut short");
            }
            let mut log = Vec::with_capacity(n);
            for _ in 0..n {
                let at = take_u64(s)?;
                let (h, rest) = s.split_at(4);
                log.push((at, u32::from_le_bytes(h.try_into().expect("4"))));
                *s = rest;
            }
            *self.log[c].borrow_mut() = log;
        }
        Ok(())
    }
}

impl Drop for Wires {
    fn drop(&mut self) {
        live_set(|s| s.remove(&(&self.abi as *const JnWires as usize)));
    }
}

fn take_u64(s: &mut &[u8]) -> Result<u64, &'static str> {
    if s.len() < 8 {
        return Err("a system state cut short");
    }
    let (v, rest) = s.split_at(8);
    *s = rest;
    Ok(u64::from_le_bytes(v.try_into().expect("8")))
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
                while cpu.cycles < until {
                    wires.started(i, cpu.cycles);
                    cpu.step(&mut dev);
                }
            }
            None => {
                while cpu.cycles < until {
                    wires.started(i, cpu.cycles);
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

const STATE_VERSION: u32 = 1;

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
        let clocks: Vec<u64> = cores.iter().map(|c| c.hz()).collect();
        if clocks.len() != wires.cores()
            || clocks
                .iter()
                .enumerate()
                .any(|(i, &f)| wires.lcm / f != wires.k[i])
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
        self.cores[0].cycles() * self.wires.k[0]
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
        self.wires.laggers.set((n > 1).then_some((laggers, n - 1)));
        loop {
            let leader = unsafe { &mut *base };
            let c = leader.cycles();
            if c >= end {
                break;
            }
            let q = ((c / self.quantum + 1) * self.quantum).min(end);
            leader.run(q, self.wires);
            let s = leader.cycles() * self.wires.k[0];
            self.wires.started(0, leader.cycles());
            self.wires.catch_up(s);
            let low = (1..n)
                .map(|i| unsafe { &*base.add(i) }.cycles() * self.wires.k[i])
                .fold(s, u64::min);
            self.wires.trim(low);
        }
        self.wires.laggers.set(None);
    }

    /// The whole system's state: each core's, then the wires'.
    pub fn save(&mut self) -> Vec<u8> {
        let mut out = STATE_VERSION.to_le_bytes().to_vec();
        out.extend((self.cores.len() as u64).to_le_bytes());
        for c in &mut self.cores {
            let mut s = Vec::new();
            c.save(&mut s);
            out.extend(c.hz().to_le_bytes());
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s);
        }
        self.wires.save(&mut out);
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
        for c in &self.cores {
            if take_u64(&mut s)? != c.hz() {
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
        self.wires.load(&mut s)?;
        if !s.is_empty() {
            return Err("a system state with bytes left over");
        }
        Ok(())
    }
}
