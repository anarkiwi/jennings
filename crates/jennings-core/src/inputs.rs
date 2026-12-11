//! Calls whose data loads of input addresses are each made again with every other byte.
//!
//! An input is an address whose value the program does not determine (a noise generator's
//! readback): every data load of one is a *read* that may return any byte. A read's *window*
//! runs from the instruction that makes it to the next instruction that reads an input, the
//! next arrival at a cut PC (in a call that is cut) or the call's return. For each other byte
//! the read is made again from its instruction's start and stepped beside the call's own
//! run: it must arrive at the same instructions and make the same accesses step by step, and
//! come to hold what the call's own run holds (every register, and every byte of memory but
//! those of input and volatile addresses) within the window, but the registers the next
//! instruction writes before reading where the window ends at it (A at the return). What
//! differs first is told with the read's site ([`Change`]), and so are the volatile addresses
//! a read's value is left in ([`Checked::reached`]).
//!
//! With [`Check::returns`], X, Y and the flags held otherwise at a return are kept apart
//! ([`Checked::pending`]) with the registers some run reads before writing them
//! ([`Checked::live`]): they are state only where those meet.
//!
//! The runs made again of a window are a function of the registers where it starts and the
//! bytes the call's own run reads before writing them in the steps those runs took; a window
//! of a read alike an earlier one in those is not made again ([`Checked::alike`]).

use crate::access::{Accesses, Remap, ZERO};
use crate::bus::Bus;
use crate::cpu::Cpu;
use crate::memo::{reg_use, regs};
use crate::run::{returned, AddrSet, Stop};
use crate::taint::{ended, FxMap, FxSet, REG};

/// The windows kept to tell a window alike an earlier one, at most.
const MEMO: usize = 1 << 16;
/// The lengths of window kept per read site, at most.
const LENGTHS: usize = 8;

const LOAD: u32 = 0;
const STORE: u32 = 1;
const READ: u32 = 2;
const WRITE: u32 = 3;
const PULL: u32 = 4;
const PUSH: u32 = 5;

/// The registers a run made again may hold otherwise at a return, kept apart: X, Y, the flags.
const RETURNED: u16 = 1 << 1 | 1 << 2 | 0x6F00;

/// Runs made again settled within the window.
const WITHIN: u8 = 0;
const NEXT: u8 = 1;
const ARRIVE: u8 = 2;
const RETURN: u8 = 3;
const STOP: u8 = 4;

/// What a read made again with another byte did otherwise than the call's own run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// Control went from the instruction at `at` to `to`, not to `was`.
    Edge { at: u16, to: u16, was: u16 },
    /// The instruction at `at` made other accesses.
    Access { at: u16 },
    /// The call returned, passed its cycles or jammed by the instruction at `at` otherwise.
    Ends { at: u16 },
    /// The instruction at `at` read an input otherwise than by one data load.
    Read { at: u16 },
    /// Location `loc` (an address, or `REG` + a register index) held otherwise where the
    /// window ended.
    State { loc: u32 },
}

/// The first change a read site's runs made again showed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Depends {
    /// The instruction that read and the input it read.
    pub pc: u16,
    pub addr: u16,
    /// The call, counted from the first run, and the byte the read was made again with.
    pub call: usize,
    pub value: u8,
    pub change: Change,
}

/// What [`Check`] found over the calls it ran.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Checked {
    /// The calls run that returned.
    pub calls: usize,
    /// `(pc, address)` of every read, ascending.
    pub reads: Vec<(u16, u16)>,
    /// `(pc, address, segment)` of the reads in cut calls, ascending.
    pub segments: Vec<(u16, u16, u32)>,
    /// Per read site that showed one, ascending by site.
    pub depends: Vec<Depends>,
    /// `(pc, address, volatile)`: a volatile address a read's runs made again left otherwise.
    pub reached: Vec<(u16, u16, u16)>,
    /// The runs made again.
    pub forks: u64,
    /// The windows of reads, and those not made again for being alike an earlier one.
    pub windows: u64,
    pub alike: u64,
    /// Whether the runs made again reached the bound and the rest were not made.
    pub exhausted: bool,
    /// `(pc, address, call, value, registers)` per read site whose runs made again held the
    /// registers (bit `r` for index `r`) otherwise at a return, with the first such run.
    pub pending: Vec<(u16, u16, usize, u8, u16)>,
    /// The registers some call (some segment's run, in a cut call) reads before writing.
    pub live: u16,
}

/// What every call is checked with.
struct Setup {
    inputs: AddrSet,
    volatile: AddrSet,
    cuts: AddrSet,
    cut: bool,
    lead: usize,
    budget: u64,
    returns: bool,
}

/// The call's own run through one window, step by step.
#[derive(Default)]
struct Window {
    pcs: Vec<u16>,
    after: Vec<Cpu>,
    acc_end: Vec<usize>,
    accs: Vec<u32>,
    write_end: Vec<usize>,
    /// `(address, byte after the step)` of each step's writes.
    writes: Vec<(u16, u8)>,
    /// `(address, byte before)` of every write, in order.
    undo: Vec<(u16, u8)>,
    read_end: Vec<usize>,
    /// `(address, byte)` of each step's reads of memory, fetches too.
    reads: Vec<(u16, u8)>,
}

impl Window {
    fn clear(&mut self) {
        self.pcs.clear();
        self.after.clear();
        self.acc_end.clear();
        self.accs.clear();
        self.write_end.clear();
        self.writes.clear();
        self.undo.clear();
        self.read_end.clear();
        self.reads.clear();
    }

    fn part<'a, T>(v: &'a [T], ends: &[usize], j: usize) -> &'a [T] {
        &v[if j == 0 { 0 } else { ends[j - 1] }..ends[j]]
    }

    fn accs(&self, j: usize) -> &[u32] {
        Self::part(&self.accs, &self.acc_end, j)
    }

    fn writes(&self, j: usize) -> &[(u16, u8)] {
        Self::part(&self.writes, &self.write_end, j)
    }

    fn reads(&self, j: usize) -> &[(u16, u8)] {
        Self::part(&self.reads, &self.read_end, j)
    }
}

/// What a run made again keeps while it runs.
#[derive(Default)]
struct Scratch {
    log: Vec<(u16, u8)>,
    old: FxMap<u16, u8>,
    theirs: FxMap<u16, u8>,
    diff: FxSet<u16>,
    seen: FxSet<u16>,
}

impl Scratch {
    fn clear(&mut self) {
        self.log.clear();
        self.old.clear();
        self.theirs.clear();
        self.diff.clear();
    }
}

#[derive(Default)]
struct Found {
    calls: usize,
    reads: FxSet<(u16, u16)>,
    segments: FxSet<(u16, u16, u32)>,
    depends: FxMap<(u16, u16), Depends>,
    reached: FxSet<(u16, u16, u16)>,
    forks: u64,
    windows: u64,
    alike: u64,
    exhausted: bool,
    pending: FxMap<(u16, u16), (usize, u8, u16)>,
    live: u16,
    written: u16,
    memo: FxSet<((u16, u16), Vec<u8>)>,
    lengths: FxMap<(u16, u16), Vec<(usize, u8)>>,
    window: Window,
    scratch: Scratch,
}

impl Found {
    fn depend(&mut self, site: (u16, u16), call: usize, value: u8, change: Change) {
        self.depends.entry(site).or_insert(Depends {
            pc: site.0,
            addr: site.1,
            call,
            value,
            change,
        });
    }

    fn pend(&mut self, site: (u16, u16), call: usize, value: u8, regs: u16) {
        if regs != 0 {
            self.pending.entry(site).or_insert((call, value, 0)).2 |= regs;
        }
    }

    /// Note the registers the instruction `op` reads before the run wrote them.
    #[inline(always)]
    fn used(&mut self, op: u8) {
        let (reads, writes) = reg_use(op);
        self.live |= reads & !self.written;
        self.written |= writes;
    }
}

/// `inner` with each instruction's accesses, writes and reads kept, its first read of an input
/// answered with `subst` where given.
struct Rec<'a, B: Bus> {
    inner: &'a mut B,
    inputs: &'a AddrSet,
    subst: Option<u8>,
    loads: u32,
    load_at: u16,
    load_v: u8,
    other: Option<u16>,
    accs: Vec<u32>,
    writes: Vec<(u16, u8)>,
    reads: Vec<(u16, u8)>,
}

impl<'a, B: Bus> Rec<'a, B> {
    fn new(inner: &'a mut B, inputs: &'a AddrSet) -> Self {
        Rec {
            inner,
            inputs,
            subst: None,
            loads: 0,
            load_at: 0,
            load_v: 0,
            other: None,
            accs: Vec::new(),
            writes: Vec::new(),
            reads: Vec::new(),
        }
    }

    fn begin(&mut self) {
        self.loads = 0;
        self.other = None;
        self.accs.clear();
        self.writes.clear();
        self.reads.clear();
    }

    /// Put back what the instruction wrote.
    fn undo(&mut self) {
        for &(a, old) in self.writes.iter().rev() {
            self.inner.poke(a, old);
        }
        self.writes.clear();
    }

    /// The address a data access of `addr` reaches, None for a [`ZERO`] read.
    #[inline(always)]
    fn reached(&self, addr: u16) -> Option<u16> {
        match self.inner.target(addr) {
            None => Some(addr),
            Some(ZERO) => None,
            Some(s) => Some(s as u16),
        }
    }

    #[inline(always)]
    fn note(&mut self, kind: u32, addr: u16, v: u8) {
        self.accs.push(kind << 16 | addr as u32);
        if let Some(at) = self.reached(addr) {
            self.reads.push((at, v));
            if self.inputs.contains(at) {
                self.other = Some(at);
            }
        }
    }

    #[inline(always)]
    fn wrote(&mut self, kind: u32, addr: u16) {
        self.accs.push(kind << 16 | addr as u32);
        let old = self.inner.peek(addr);
        self.writes.push((addr, old));
    }
}

impl<B: Bus> Bus for Rec<'_, B> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        let v = self.inner.read(addr);
        self.note(READ, addr, v);
        v
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.wrote(WRITE, addr);
        self.inner.write(addr, v)
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        let v = self.inner.fetch(addr);
        self.reads.push((addr, v));
        if self.inputs.contains(addr) {
            self.other = Some(addr);
        }
        v
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        let v = self.inner.load(addr);
        self.accs.push(LOAD << 16 | addr as u32);
        match self.reached(addr) {
            Some(at) if self.inputs.contains(at) => {
                self.loads += 1;
                if self.loads == 1 {
                    self.load_at = at;
                    self.load_v = v;
                    if let Some(s) = self.subst {
                        return s;
                    }
                }
                v
            }
            Some(at) => {
                self.reads.push((at, v));
                v
            }
            None => v,
        }
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.wrote(STORE, addr);
        self.inner.store(addr, v)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        let v = self.inner.stack_read(addr);
        self.note(PULL, addr, v);
        v
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.wrote(PUSH, addr);
        self.inner.stack_write(addr, v)
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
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

/// `v` ascending.
fn sorted<T: Ord>(mut v: Vec<T>) -> Vec<T> {
    v.sort_unstable();
    v
}

/// What one call is run with.
#[derive(Clone, Copy)]
struct Ctx {
    base: u8,
    end: u64,
    cut: bool,
    call: usize,
}

/// Whether `a` and `b` hold the same PC and registers but those of `dead` (bit `r` for
/// register index `r`).
fn same(a: &Cpu, b: &Cpu, dead: u16) -> bool {
    let (x, y) = (regs(a), regs(b));
    a.pc == b.pc && (0..16).all(|r| dead >> r & 1 != 0 || x[r] == y[r])
}

/// The first location `a` and `b` hold otherwise, the registers of `dead` aside, then of
/// `diff`.
fn differing(a: &Cpu, b: &Cpu, dead: u16, diff: &[u16]) -> Option<u32> {
    let (x, y) = (regs(a), regs(b));
    let reg = (0..16).find(|&r| dead >> r & 1 == 0 && x[r] != y[r]);
    let reg = reg.map(|r| REG + r as u32);
    reg.or_else(|| diff.iter().min().map(|&a| a as u32))
}

impl Setup {
    /// Whether a byte of `a` held otherwise is of no state: an input or a volatile address.
    #[inline(always)]
    fn loose(&self, a: u16) -> bool {
        self.inputs.contains(a) || self.volatile.contains(a)
    }
}

/// The calls of an entry checked for what their reads of inputs reach.
pub struct Check {
    setup: Setup,
    found: Found,
}

/// What every call of a run is called with: the PC, A, and the cycles it may take.
#[derive(Clone, Copy)]
struct Entry {
    pc: u16,
    acc: u8,
    max_cycles: u64,
}

impl Check {
    /// A check of reads of `inputs`, `volatile` the addresses that hold no state; calls after
    /// the first `lead` are cut at `cuts`; at most `budget` runs are made again (0: none).
    pub fn new(inputs: AddrSet, volatile: AddrSet, cuts: &[u16], lead: usize, budget: u64) -> Self {
        Check {
            setup: Setup {
                inputs,
                volatile,
                cuts: cuts.iter().copied().collect(),
                cut: !cuts.is_empty(),
                lead,
                budget,
                returns: false,
            },
            found: Found::default(),
        }
    }

    /// The check with X, Y and the flags held otherwise at a return kept apart as
    /// [`Checked::pending`] rather than told as a change.
    pub fn returns(mut self) -> Self {
        self.setup.returns = true;
        self
    }

    /// Run `calls` more calls of `pc` with `A = acc` (each as [`crate::run_to_rts`], `remap`
    /// applied) from `cpu` and `bus`: [`Stop::Sp`] unless the last ended otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B: Bus>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut B,
        pc: u16,
        acc: u8,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Remap>,
        mut stopped: impl FnMut() -> bool,
    ) -> Stop {
        let entry = Entry {
            pc,
            acc,
            max_cycles,
        };
        for _ in 0..calls {
            let stop = match remap {
                Some(r) => {
                    let mut redirected = Accesses::remapped(bus, r);
                    self.call(cpu, &mut redirected, entry, &mut stopped)
                }
                None => self.call(cpu, bus, entry, &mut stopped),
            };
            if let Some(s) = ended(cpu, stop) {
                return s;
            }
            self.found.calls += 1;
        }
        Stop::Sp
    }

    /// What the calls run so far found.
    pub fn checked(&self) -> Checked {
        let f = &self.found;
        let mut depends: Vec<Depends> = f.depends.values().copied().collect();
        depends.sort_unstable_by_key(|d| (d.pc, d.addr));
        Checked {
            calls: f.calls,
            reads: sorted(f.reads.iter().copied().collect()),
            segments: sorted(f.segments.iter().copied().collect()),
            depends,
            reached: sorted(f.reached.iter().copied().collect()),
            forks: f.forks,
            windows: f.windows,
            alike: f.alike,
            exhausted: f.exhausted,
            pending: sorted(
                f.pending
                    .iter()
                    .map(|(&(pc, addr), &(call, value, regs))| (pc, addr, call, value, regs))
                    .collect(),
            ),
            live: f.live,
        }
    }

    fn call<B: Bus>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut B,
        entry: Entry,
        stopped: &mut impl FnMut() -> bool,
    ) -> Stop {
        let (setup, found) = (&self.setup, &mut self.found);
        let ctx = Ctx {
            base: cpu.sp,
            end: cpu
                .cycles
                .saturating_add(entry.max_cycles)
                .saturating_add(1),
            cut: setup.cut && found.calls >= setup.lead,
            call: found.calls,
        };
        for byte in [0x00, 0x01] {
            bus.write(0x100 | cpu.sp as u16, byte);
            cpu.sp = cpu.sp.wrapping_sub(1);
        }
        cpu.a = entry.acc;
        cpu.pc = entry.pc;
        let mut rec = Rec::new(bus, &setup.inputs);
        let (mut seg, mut first) = (0u32, true);
        found.written = 0;
        loop {
            if cpu.sp as i32 > ctx.base as i32 - 1 {
                return returned(cpu, ctx.base as i32);
            }
            if cpu.cycles >= ctx.end {
                return Stop::Cycles;
            }
            if ctx.cut && !first && setup.cuts.contains(cpu.pc) {
                seg += 1;
                found.written = 0;
            }
            first = false;
            let before = cpu.clone();
            let (op, written) = (rec.inner.peek(cpu.pc), found.written);
            found.used(op);
            rec.begin();
            cpu.step(&mut rec);
            if stopped() {
                return Stop::Stopped;
            }
            if rec.loads == 0 && rec.other.is_none() {
                continue;
            }
            let site = (before.pc, rec.other.unwrap_or(rec.load_at));
            if rec.loads > 0 {
                found.reads.insert((before.pc, rec.load_at));
                if ctx.cut {
                    found.segments.insert((before.pc, rec.load_at, seg));
                }
            }
            if found.depends.contains_key(&site) || found.exhausted {
                continue;
            }
            if rec.other.is_some() || rec.loads > 1 {
                found.depend(site, ctx.call, rec.load_v, Change::Read { at: before.pc });
                continue;
            }
            rec.undo();
            *cpu = before;
            found.written = written;
            if !window(setup, found, cpu, &mut rec, ctx, stopped) {
                return Stop::Stopped;
            }
        }
    }
}

/// The window of the read `cpu` is about to make: the call's own run through it kept, the
/// read made again with every other byte, `cpu` and the bus left at the window's end. False
/// where `stopped` asked to stop.
fn window<B: Bus>(
    setup: &Setup,
    found: &mut Found,
    cpu: &mut Cpu,
    rec: &mut Rec<B>,
    ctx: Ctx,
    stopped: &mut impl FnMut() -> bool,
) -> bool {
    let start = cpu.clone();
    let w = &mut found.window;
    w.clear();
    let (mut site, mut held, mut kind) = ((0, 0), 0, NEXT);
    loop {
        let j = w.pcs.len();
        if j > 0 {
            if cpu.sp as i32 > ctx.base as i32 - 1 {
                kind = RETURN;
                break;
            }
            if cpu.cycles >= ctx.end {
                kind = STOP;
                break;
            }
            if ctx.cut && setup.cuts.contains(cpu.pc) {
                kind = ARRIVE;
                break;
            }
        }
        let before = cpu.clone();
        let (op, written) = (rec.inner.peek(cpu.pc), found.written);
        let (reads, writes) = reg_use(op);
        found.live |= reads & !written;
        found.written |= writes;
        rec.begin();
        cpu.step(rec);
        if j > 0 && (rec.loads > 0 || rec.other.is_some()) {
            rec.undo();
            *cpu = before;
            found.written = written;
            break;
        }
        if j == 0 {
            (site, held) = ((before.pc, rec.load_at), rec.load_v);
        }
        w.pcs.push(before.pc);
        w.after.push(cpu.clone());
        w.accs.extend_from_slice(&rec.accs);
        w.acc_end.push(w.accs.len());
        w.reads.extend_from_slice(&rec.reads);
        w.read_end.push(w.reads.len());
        w.undo.extend_from_slice(&rec.writes);
        for &(a, _) in &rec.writes {
            w.writes.push((a, rec.inner.peek(a)));
        }
        w.write_end.push(w.writes.len());
        if stopped() {
            return false;
        }
        if cpu.jammed {
            kind = STOP;
            break;
        }
    }
    found.windows += 1;
    let finals: Vec<(u16, u8)> = w
        .undo
        .iter()
        .map(|&(a, _)| (a, rec.inner.peek(a)))
        .collect();
    for &(a, old) in w.undo.iter().rev() {
        rec.inner.poke(a, old);
    }
    if !alike(setup, found, &start, ctx, site, kind) {
        made(setup, found, &start, rec, ctx, (site, held, kind));
    }
    for &(a, v) in &finals {
        rec.inner.poke(a, v);
    }
    true
}

/// The key of the window kept in `found` over its first `steps` steps, ended by `kind`: the
/// registers where it starts and the bytes it reads before writing them, inputs aside.
fn key(setup: &Setup, found: &mut Found, start: &Cpu, ctx: Ctx, steps: usize, kind: u8) -> Vec<u8> {
    let (w, seen) = (&found.window, &mut found.scratch.seen);
    seen.clear();
    let mut k = regs(start).to_vec();
    k.extend_from_slice(&[ctx.base, ctx.cut as u8, kind]);
    k.extend_from_slice(&(steps as u32).to_le_bytes());
    let mut written = FxSet::default();
    for j in 0..steps {
        for &(a, v) in w.reads(j) {
            if !written.contains(&a) && !setup.inputs.contains(a) && seen.insert(a) {
                k.extend_from_slice(&a.to_le_bytes());
                k.push(v);
            }
        }
        written.extend(w.writes(j).iter().map(|p| p.0));
    }
    k
}

/// Whether the window kept in `found` is alike one of `site` whose runs made again all
/// settled, as they would again.
fn alike(
    setup: &Setup,
    found: &mut Found,
    start: &Cpu,
    ctx: Ctx,
    site: (u16, u16),
    kind: u8,
) -> bool {
    let n = found.window.pcs.len();
    let lengths = found.lengths.get(&site).cloned().unwrap_or_default();
    for (l, k) in lengths {
        let fits = if k == WITHIN {
            n >= l
        } else {
            n == l && kind == k
        };
        if fits {
            let key = key(setup, found, start, ctx, l, k);
            if found.memo.contains(&(site, key)) {
                found.alike += 1;
                return true;
            }
        }
    }
    false
}

/// Make the read of the window kept in `found` again with every other byte than `held`,
/// `how` its `(site, held, kind)`; the bus is at the window's start and left there.
fn made<B: Bus>(
    setup: &Setup,
    found: &mut Found,
    start: &Cpu,
    rec: &mut Rec<B>,
    ctx: Ctx,
    how: ((u16, u16), u8, u8),
) {
    let (site, held, kind) = how;
    let (mut most, mut whole) = (0, false);
    for v in (0..=255u8).filter(|&v| v != held) {
        if found.forks >= setup.budget {
            found.exhausted = true;
            return;
        }
        found.forks += 1;
        match fork(setup, found, start, rec, ctx, (v, kind)) {
            Ok((steps, end, reached, returned)) => {
                most = most.max(steps);
                whole |= end;
                found.pend(site, ctx.call, v, returned);
                for a in reached {
                    found.reached.insert((site.0, site.1, a));
                }
            }
            Err(change) => {
                found.depend(site, ctx.call, v, change);
                return;
            }
        }
    }
    let k = if whole { kind } else { WITHIN };
    let key = key(setup, found, start, ctx, most, k);
    let lengths = found.lengths.entry(site).or_default();
    if !lengths.contains(&(most, k)) && lengths.len() < LENGTHS {
        lengths.push((most, k));
    }
    if found.memo.len() < MEMO {
        found.memo.insert((site, key));
    }
}

/// The read of the window kept in `found` made again with `v` (`how` is `(v, kind)`): the
/// steps it took to settle, whether it ran to the window's end, the volatile addresses it
/// left otherwise and the registers held otherwise at a return; else what changed.
fn fork<B: Bus>(
    setup: &Setup,
    found: &mut Found,
    start: &Cpu,
    rec: &mut Rec<B>,
    ctx: Ctx,
    how: (u8, u8),
) -> Result<(usize, bool, Vec<u16>, u16), Change> {
    let (v, kind) = how;
    let (w, s) = (&found.window, &mut found.scratch);
    s.clear();
    let mut c = start.clone();
    rec.subst = Some(v);
    let n = w.pcs.len();
    let mut got = None;
    for j in 0..n {
        if j > 0 {
            let prev = w.pcs[j - 1];
            if c.sp as i32 > ctx.base as i32 - 1 || c.cycles >= ctx.end {
                got = Some(Err(Change::Ends { at: prev }));
                break;
            }
            if c.pc != w.pcs[j] {
                let (to, was) = (c.pc, w.pcs[j]);
                got = Some(Err(Change::Edge { at: prev, to, was }));
                break;
            }
        }
        rec.begin();
        c.step(rec);
        rec.subst = None;
        for &(a, old) in &rec.writes {
            s.log.push((a, old));
            s.old.entry(a).or_insert(old);
        }
        let at = w.pcs[j];
        if rec.accs != w.accs(j) {
            got = Some(Err(Change::Access { at }));
            break;
        }
        if rec.other.is_some() || (j > 0 && rec.loads > 0) {
            got = Some(Err(Change::Read { at }));
            break;
        }
        if c.jammed != w.after[j].jammed {
            got = Some(Err(Change::Ends { at }));
            break;
        }
        for &(a, after) in w.writes(j) {
            s.theirs.insert(a, after);
        }
        let touched = rec
            .writes
            .iter()
            .map(|p| p.0)
            .chain(w.writes(j).iter().map(|p| p.0));
        for a in touched.collect::<Vec<u16>>() {
            let mine = rec.inner.peek(a);
            let was = s.old.get(&a).copied().unwrap_or(mine);
            if mine != s.theirs.get(&a).copied().unwrap_or(was) {
                s.diff.insert(a);
            } else {
                s.diff.remove(&a);
            }
        }
        if same(&c, &w.after[j], 0) && s.diff.iter().all(|&a| setup.loose(a)) {
            got = Some(Ok((j + 1, false)));
            break;
        }
    }
    let got = got.unwrap_or_else(|| {
        let theirs = &w.after[n - 1];
        let dead = match kind {
            RETURN if setup.returns => 1 | RETURNED,
            RETURN => 1,
            NEXT => {
                let (reads, writes) = reg_use(rec.inner.peek(theirs.pc));
                writes & !reads
            }
            _ => 0,
        };
        if same(&c, theirs, dead) && s.diff.iter().all(|&a| setup.loose(a)) {
            return Ok((n, true));
        }
        if c.pc != theirs.pc {
            let (at, to, was) = (w.pcs[n - 1], c.pc, theirs.pc);
            return Err(Change::Edge { at, to, was });
        }
        let left: Vec<u16> = s
            .diff
            .iter()
            .copied()
            .filter(|&a| !setup.loose(a))
            .collect();
        let loc = differing(&c, theirs, dead, &left).unwrap_or(REG);
        Err(Change::State { loc })
    });
    let reached: Vec<u16> = match got {
        Ok(_) => s
            .diff
            .iter()
            .copied()
            .filter(|&a| !setup.inputs.contains(a))
            .collect(),
        Err(_) => Vec::new(),
    };
    for &(a, old) in s.log.iter().rev() {
        rec.inner.poke(a, old);
    }
    let returned = match (&got, kind) {
        (Ok((_, true)), RETURN) if setup.returns => {
            let (x, y) = (regs(&c), regs(&w.after[n - 1]));
            (0..16)
                .filter(|&r| RETURNED >> r & 1 != 0 && x[r] != y[r])
                .fold(0u16, |m, r| m | 1 << r)
        }
        _ => 0,
    };
    got.map(|(steps, end)| (steps, end, reached, returned))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAY: u16 = 0x1000;
    const CELL: u16 = 0x2000;
    const TAB: u16 = 0x2010;
    const INPUT: u16 = 0xB41B;

    fn image(code: &[u8]) -> Box<[u8; 0x10000]> {
        let mut ram = Box::new([0u8; 0x10000]);
        ram[PLAY as usize..][..code.len()].copy_from_slice(code);
        ram
    }

    fn io() -> AddrSet {
        let mut s = AddrSet::default();
        s.insert_range(0xB000, 0xC000);
        s
    }

    fn checked(ram: &mut [u8; 0x10000], calls: usize, cuts: &[u16], lead: usize) -> Checked {
        let inputs: AddrSet = [INPUT, INPUT + 1].into_iter().collect();
        let mut check = Check::new(inputs, io(), cuts, lead, 1 << 20);
        let stop = check.run(&mut Cpu::new(), ram, PLAY, 0, 10_000, calls, None, || false);
        assert_eq!(stop, Stop::Sp);
        check.checked()
    }

    /// `lda $b41b / sta $b40f / lda #0`.
    const TO_OUT: [u8; 8] = [0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0xA9, 0x00];

    #[test]
    fn a_read_stored_to_a_volatile_address_settles_and_is_told_where_it_was_left() {
        let mut ram = image(&[&TO_OUT[..], &[0x60]].concat());
        let got = checked(&mut ram, 3, &[], 0);
        assert_eq!(got.calls, 3);
        assert_eq!(got.reads, [(PLAY, INPUT)]);
        assert!(got.depends.is_empty() && !got.exhausted);
        assert_eq!(got.reached, [(PLAY, INPUT, 0xB40F)]);
        assert_eq!((got.windows, got.forks, got.alike), (3, 510, 1));
    }

    #[test]
    fn a_read_left_in_a_at_the_return_is_of_no_state_but_in_a_flag_is() {
        let mut ram = image(&[0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0x60]);
        let got = checked(&mut ram, 1, &[], 0);
        assert_eq!(got.depends[0].change, Change::State { loc: REG + 9 });
        let mut ram = image(&[0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0xA2, 0x00, 0x60]);
        let got = checked(&mut ram, 1, &[], 0);
        assert!(got.depends.is_empty() && got.forks == 255);
    }

    #[test]
    fn a_branch_on_a_read_is_a_change_of_edge() {
        // lda $b41b / bpl +3 / inc $b404 / lda #0 / rts
        let code = [
            0xAD, 0x1B, 0xB4, 0x10, 0x03, 0xEE, 0x04, 0xB4, 0xA9, 0x00, 0x60,
        ];
        let mut ram = image(&code);
        let got = checked(&mut ram, 1, &[], 0);
        let d = got.depends[0];
        assert_eq!((d.pc, d.addr, d.call, d.value), (PLAY, INPUT, 0, 0x80));
        let (at, to, was) = (PLAY + 3, PLAY + 5, PLAY + 8);
        assert_eq!(d.change, Change::Edge { at, to, was });
    }

    #[test]
    fn a_read_kept_in_memory_is_a_change_of_state_and_an_index_one_of_access() {
        // lda $b41b / sta CELL / lda #0 / rts
        let mut ram = image(&[0xAD, 0x1B, 0xB4, 0x8D, 0x00, 0x20, 0xA9, 0x00, 0x60]);
        let got = checked(&mut ram, 1, &[], 0);
        assert_eq!(got.depends[0].change, Change::State { loc: CELL as u32 });
        // ldx $b41b / lda TAB,x / sta $b401 / ldx #0 / rts
        let code = [
            0xAE, 0x1B, 0xB4, 0xBD, 0x10, 0x20, 0x8D, 0x01, 0xB4, 0xA2, 0, 0x60,
        ];
        let got = checked(&mut image(&code), 1, &[], 0);
        assert_eq!(got.depends[0].change, Change::Access { at: PLAY + 3 });
        assert_eq!(TAB, 0x2010);
    }

    #[test]
    fn a_read_must_settle_before_the_next() {
        // lda $b41b / and $b41b / sta CELL / rts: each read alone gives 0, both together not
        let code = [0xAD, 0x1B, 0xB4, 0x2D, 0x1B, 0xB4, 0x8D, 0x00, 0x20, 0x60];
        let got = checked(&mut image(&code), 1, &[], 0);
        assert_eq!(got.reads, [(PLAY, INPUT), (PLAY + 3, INPUT)]);
        let first = got.depends[0];
        assert_eq!((first.pc, first.change), (PLAY, Change::State { loc: REG }));
        assert_eq!(
            got.depends.len(),
            1,
            "the second alone, after the first as read, settles"
        );
    }

    #[test]
    fn what_the_next_read_overwrites_need_not_settle() {
        // lda $b41b / sta $b40f / lda $b43c / sta $b401 / lda #0 / rts
        let code = [
            0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0xAD, 0x3C, 0xB4, 0x8D, 0x01, 0xB4,
        ];
        let mut ram = image(&[&code[..], &[0xA9, 0x00, 0x60]].concat());
        let mut check = Check::new([INPUT, 0xB43C].into_iter().collect(), io(), &[], 0, 1 << 20);
        check.run(&mut Cpu::new(), &mut *ram, PLAY, 0, 10_000, 1, None, || {
            false
        });
        let got = check.checked();
        assert!(got.depends.is_empty() && got.forks == 510);
        assert_eq!(
            got.reached,
            [(PLAY, INPUT, 0xB40F), (PLAY + 6, 0xB43C, 0xB401)]
        );
    }

    #[test]
    fn a_read_must_settle_before_the_next_arrival_in_a_cut_call() {
        // lda $b41b / nop / lda #0 / rts, cut at the nop after one whole call
        let code = [0xAD, 0x1B, 0xB4, 0xEA, 0xA9, 0x00, 0x60];
        let got = checked(&mut image(&code), 1, &[PLAY + 3], 0);
        assert_eq!(got.depends[0].change, Change::State { loc: REG });
        let got = checked(&mut image(&code), 1, &[PLAY + 3], 1);
        assert!(got.depends.is_empty() && got.segments.is_empty());
        let got = checked(&mut image(&code), 2, &[PLAY + 6], 1);
        assert!(got.depends.is_empty());
        assert_eq!(got.segments, [(PLAY, INPUT, 0)]);
    }

    #[test]
    fn a_read_of_an_input_as_code_or_twice_at_once_is_told() {
        // jmp ($b41b)
        let mut ram = image(&[0x6C, 0x1B, 0xB4]);
        ram[INPUT as usize] = 0x03;
        ram[INPUT as usize + 1] = 0x10;
        ram[0x1003] = 0x60;
        let got = checked(&mut ram, 1, &[], 0);
        assert_eq!(got.depends[0].change, Change::Read { at: PLAY });
        assert!(got.reads.is_empty());
    }

    #[test]
    fn a_window_alike_but_in_a_register_or_a_byte_it_reads_is_made_again() {
        // lda $b41b / sax CELL / lda #0 / inx / rts: A & X stored, X 0 in the first call only
        let code = [0xAD, 0x1B, 0xB4, 0x8F, 0x00, 0x20, 0xA9, 0x00, 0xE8, 0x60];
        let got = checked(&mut image(&code), 2, &[], 0);
        let d = got.depends[0];
        assert_eq!((d.call, d.change), (1, Change::State { loc: CELL as u32 }));
        // lda $b41b / and TAB / sta CELL / lda #0 / inc TAB / rts: TAB 0 in the first call only
        let code = [
            0xAD, 0x1B, 0xB4, 0x2D, 0x10, 0x20, 0x8D, 0x00, 0x20, 0xA9, 0x00,
        ];
        let mut ram = image(&[&code[..], &[0xEE, 0x10, 0x20, 0x60]].concat());
        let got = checked(&mut ram, 2, &[], 0);
        let d = got.depends[0];
        assert_eq!((d.call, d.change), (1, Change::State { loc: CELL as u32 }));
    }

    #[test]
    fn a_window_ended_at_the_return_is_alike_only_one_ended_there() {
        let mut ram = image(&[0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0xA9, 0x00, 0x60]);
        let got = checked(&mut ram, 3, &[], 0);
        assert!(got.depends.is_empty() && got.alike == 1 && got.windows == 3);
    }

    #[test]
    fn an_input_run_as_code_is_told() {
        // jmp $b41b, an rts there
        let mut ram = image(&[0x4C, 0x1B, 0xB4]);
        ram[INPUT as usize] = 0x60;
        let got = checked(&mut ram, 1, &[], 0);
        assert_eq!(got.depends[0].change, Change::Read { at: INPUT });
        assert_eq!((got.depends[0].pc, got.depends[0].addr), (INPUT, INPUT));
    }

    fn returning(code: &[u8]) -> Checked {
        let mut ram = image(code);
        let inputs: AddrSet = [INPUT].into_iter().collect();
        let mut check = Check::new(inputs, io(), &[], 0, 1 << 20).returns();
        let stop = check.run(&mut Cpu::new(), &mut *ram, PLAY, 0, 10_000, 3, None, || {
            false
        });
        assert_eq!(stop, Stop::Sp);
        check.checked()
    }

    #[test]
    fn registers_held_otherwise_at_a_return_are_kept_apart_with_those_read_unwritten() {
        // lda $b41b / sta $b40f / rts: N and Z otherwise, and no call reads them unwritten
        let got = returning(&[0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0x60]);
        assert!(got.depends.is_empty() && got.forks == 510 && got.alike == 1);
        let (n, z) = (1u16 << 14, 1u16 << 9);
        assert_eq!(got.pending, [(PLAY, INPUT, 0, 0x01, n | z)]);
        assert_eq!(got.live & (n | z), 0);
        // bcc +3 / inc $b401 / lda $b41b / lsr / sta $b40f / rts: C read before written
        let code = [
            0x90, 0x03, 0xEE, 0x01, 0xB4, 0xAD, 0x1B, 0xB4, 0x4A, 0x8D, 0x0F, 0xB4, 0x60,
        ];
        let got = returning(&code);
        assert!(got.depends.is_empty() && got.pending[0].4 & 1 << 8 != 0);
        assert_ne!(got.live & 1 << 8, 0);
        // stx $b401 / ldx $b41b / stx $b40f / rts: X read before written
        let code = [0x8E, 0x01, 0xB4, 0xAE, 0x1B, 0xB4, 0x8E, 0x0F, 0xB4, 0x60];
        let got = returning(&code);
        assert_eq!((got.pending[0].4 & 2, got.live & 2), (2, 2));
        // lda $b41b / stx $b401 / tax / stx $b40f / rts: X read before written in the window
        let got = returning(&[
            0xAD, 0x1B, 0xB4, 0x8E, 0x01, 0xB4, 0xAA, 0x8E, 0x0F, 0xB4, 0x60,
        ]);
        assert_eq!((got.pending[0].4 & 2, got.live & 2), (2, 2));
    }

    #[test]
    fn a_register_kept_apart_is_read_unwritten_from_a_segment_start() {
        // lda $b41b / sta $b40f / ldx #0 / nop / stx $b401 / rts: X read unwritten past the nop
        let code = [
            0xAD, 0x1B, 0xB4, 0x8D, 0x0F, 0xB4, 0xA2, 0x00, 0xEA, 0x8E, 0x01, 0xB4, 0x60,
        ];
        let live = |cuts: &[u16]| {
            let inputs: AddrSet = [INPUT].into_iter().collect();
            let mut check = Check::new(inputs, io(), cuts, 0, 1 << 20).returns();
            check.run(
                &mut Cpu::new(),
                &mut *image(&code),
                PLAY,
                0,
                10_000,
                1,
                None,
                || false,
            );
            check.checked().live
        };
        assert_eq!((live(&[]) & 2, live(&[PLAY + 8]) & 2), (0, 2));
    }

    #[test]
    fn the_bound_on_runs_made_again_is_kept() {
        let mut ram = image(&[&TO_OUT[..], &[0x60]].concat());
        let inputs: AddrSet = [INPUT].into_iter().collect();
        let mut check = Check::new(inputs, io(), &[], 0, 10);
        check.run(&mut Cpu::new(), &mut *ram, PLAY, 0, 10_000, 1, None, || {
            false
        });
        let got = check.checked();
        assert!(got.exhausted && got.forks == 10 && got.depends.is_empty());
    }
}
