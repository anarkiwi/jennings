//! The accesses and edges of [`crate::orbit::orbit`] without running its whole period: the
//! cells the calls store are grouped by which cells' next values each one changes, found by
//! trying, and the state is stepped with the groups no kept group reads masked out.
//!
//! Cells that change each other (in both directions) are one group. Masked are the groups
//! nothing reads, and those read only by masked groups whose joint period is far longer than
//! their parents'. The rest (the kept cells) repeats on its own, after a tail and a period that
//! plain stepping finds, and its calls give every access and edge the kept cells can make. A
//! masked group that changes what a call does, or feeds one that does, is followed through its
//! parents' cycle by a table of its transitions, each found by running one call, and each
//! (own state, parents' values) it meets is run once for its accesses and edges. Masked groups
//! that change nothing a call does are not followed, so the whole state's repeat is given only
//! where no such group hides it.
//!
//! The groups rest on sampling, so the result is checked: the followed groups' transitions seen
//! while stepping must agree with their tables, and stretches of calls run from states
//! predicted at far calls must reach the states predicted for the calls after them and take no
//! access or edge outside the sets. A result that fails is not returned: the orbit is found by
//! [`super::memo_orbit`] instead.

use super::{memo_orbit, Grain, MemoStats};
use crate::bus::Bus;
use crate::census::Classes;
use crate::cpu::Cpu;
use crate::orbit::{tally, within, End, Keys, Orbit, STEP};
use crate::run::AddrSet;
use crate::taint::{ended, observed_call, Fx, FxMap, Observer, LOAD, READ, REG, STACK_LOAD, STORE};
use rayon::prelude::*;

/// Whether `JENNINGS_MASK_LOG` asks for each stage to be told on stderr.
fn logging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JENNINGS_MASK_LOG").is_some())
}

macro_rules! note {
    ($t0:expr, $($arg:tt)*) => {
        if logging() {
            eprintln!("mask {:8.3}s {}", $t0.elapsed().as_secs_f64(), format!($($arg)*));
        }
    };
}

/// Calls run to find the cells the calls store and the states perturbed.
const PROBE: usize = 1 << 15;
/// States perturbed, spread over the probe's calls.
const SAMPLES: usize = 256;
/// Samples tried together before what they found is merged.
const CHUNK: usize = 32;
/// Situations run in one task.
const RUNS: usize = 256;
/// Other values given to each cell at each sampled state.
const TRIES: usize = 4;
/// The calls stepped to find the kept cells' repeat before the groups are masked again by what
/// they show, doubled each time.
const BUDGET: usize = 1 << 14;
/// The most calls stepped to find the kept cells' repeat.
const WINDOW: usize = 1 << 22;
/// The most calls a sink is followed for.
const CHAIN: usize = 1 << 27;
/// Stretches of calls run from predicted states, and their length.
const STRETCHES: u64 = 8;
const STRETCH: u64 = 256;
/// How many times its ancestors' period a read group's period with them must be to be masked.
const SPREAD: usize = 4;
/// Rounds of perturbing states spread over the calls stepped.
const ROUNDS: usize = 4;
/// Times the groups are made again with dependences a sink's conflict showed.
const RETRIES: u32 = 64;
/// Times the cells are found again after a call stores one not among them.
const ATTEMPTS: u32 = 4;
/// Registers (by `PcodeVM` index) that carry from one call into the next.
const REGS: [u32; 8] = [1, 2, 8, 9, 10, 11, 13, 14];

/// Why [`mask_orbit`] went back to [`super::memo_orbit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskFall {
    /// A call loaded a volatile address, did not return, ran out of cycles or jammed; calls
    /// started with another SP; a call stored outside the kept memory; the kept memory repeated
    /// while a register it depends on did not; or a sink mixes registers and memory.
    Unsupported,
    /// The kept cells did not repeat within the calls stepped or the limit, or the whole state
    /// repeats after more calls than the limit.
    Long,
    /// Sinks kept going from one own state and parents' values to two different states.
    Conflict,
    /// A sink did not repeat within the calls it may be followed for.
    Chain,
    /// A stretch run from a predicted state did not reach the predicted states, or took an
    /// access or edge outside the sets.
    Verify,
    /// Calls kept storing cells not found before.
    Grew,
    /// The stop probe asked to stop; the orbit is [`End::Stopped`] with nothing in it.
    Stopped,
}

/// A group of cells as [`mask_orbit`] found it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaskGroup {
    /// Its cells (memory addresses, [`REG`] plus an index for a register), ascending.
    pub cells: Vec<u32>,
    /// The cells outside it that change its cells' next values.
    pub parents: Vec<u32>,
    /// Whether no other group's cells depend on it.
    pub sink: bool,
    /// Distinct states of its cells over the calls stepped.
    pub alone: u32,
    /// Distinct states of its cells and of every cell it depends on, over the calls stepped.
    pub with: u32,
    /// The groups that depend on it, directly or not.
    pub read_by: u32,
    /// Whether changing one of its cells was seen to change what a call does.
    pub acts: bool,
    /// For a sink: its own states, and the tail and period of it with the kept cells.
    pub states: u32,
    pub tail: u64,
    pub period: u64,
}

/// What a [`mask_orbit`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaskStats {
    /// Cells the calls store (registers that vary at a call's entry included) and those kept.
    pub cells: u32,
    pub kept: u32,
    /// The groups in an order where a group comes after those it depends on.
    pub groups: Vec<MaskGroup>,
    /// Calls run by the probe, perturbed calls run, and those that did not return.
    pub probe: u64,
    pub trials: u64,
    pub lost: u64,
    /// Calls stepped to the kept cells' repeat, and that repeat's tail and period.
    pub stepped: u64,
    pub tail: u64,
    pub period: u64,
    /// Calls run to find a sink's transitions, from its states and to collect what its
    /// situations do, and from predicted states to check them.
    pub table: u64,
    pub situations: u64,
    pub verified: u64,
    /// The call at which the whole state first repeats, where every masked group that holds
    /// memory was followed.
    pub whole: Option<u64>,
    /// Times the cells were found, the last included, and dependences added where a sink
    /// went two ways from one own state and parents' values.
    pub attempts: u32,
    pub merged: u32,
    /// Why the run went back to [`super::memo_orbit`], and that run's stats.
    pub fell: Option<MaskFall>,
    pub memo: Option<MemoStats>,
}

/// The memory and registers a call starts from.
#[derive(Clone)]
struct Mach {
    ram: Box<[u8; 0x10000]>,
    cpu: Cpu,
}

impl Mach {
    #[inline(always)]
    fn get(&self, loc: u32) -> u8 {
        if loc < REG {
            return self.ram[loc as usize];
        }
        let c = &self.cpu;
        match loc - REG {
            1 => c.x,
            2 => c.y,
            8 => c.c,
            9 => c.z,
            10 => c.i,
            11 => c.d,
            13 => c.v,
            _ => c.n,
        }
    }

    #[inline(always)]
    fn put(&mut self, loc: u32, v: u8) {
        if loc < REG {
            self.ram[loc as usize] = v;
            return;
        }
        let c = &mut self.cpu;
        match loc - REG {
            1 => c.x = v,
            2 => c.y = v,
            8 => c.c = v,
            9 => c.z = v,
            10 => c.i = v,
            11 => c.d = v,
            13 => c.v = v,
            _ => c.n = v,
        }
    }
}

/// The addresses some call read before it wrote them, the bytes of its instructions among them.
struct Reads {
    stamp: Box<[u32; 0x10000]>,
    epoch: u32,
    read: Box<[bool; 0x10000]>,
}

impl Reads {
    fn new() -> Self {
        Reads {
            stamp: Box::new([0; 0x10000]),
            epoch: 0,
            read: Box::new([false; 0x10000]),
        }
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) {
        if self.stamp[addr as usize] != self.epoch {
            self.read[addr as usize] = true;
        }
    }

    #[inline(always)]
    fn store(&mut self, addr: u16) {
        self.stamp[addr as usize] = self.epoch;
    }
}

/// A call's events, as [`crate::orbit`] keeps them, and the bytes its writes replaced.
#[derive(Default)]
struct Rec {
    ev: Vec<u32>,
    log: Vec<(u16, u8)>,
    active: bool,
    events: bool,
    reads: Option<Box<Reads>>,
}

impl Rec {
    fn events() -> Self {
        Rec {
            events: true,
            ..Rec::default()
        }
    }

    /// A recorder of events that also marks what each call reads before writing.
    fn reading() -> Self {
        Rec {
            reads: Some(Box::new(Reads::new())),
            ..Rec::events()
        }
    }
}

impl Observer for Rec {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    fn note(&mut self, kind: u8, addr: u16, _c: i32) {
        if self.events && (kind == LOAD || kind == STORE) {
            self.ev.push(((kind == STORE) as u32) << 16 | addr as u32);
        }
        if let Some(r) = &mut self.reads {
            match kind {
                LOAD | STACK_LOAD | READ => r.load(addr),
                _ => r.store(addr),
            }
        }
    }

    #[inline(always)]
    fn start(&mut self, pc: u16, _op: u8) {
        self.active = true;
        if self.events {
            self.ev.push(STEP | pc as u32);
        }
        if let Some(r) = &mut self.reads {
            (0..3).for_each(|k| r.load(pc.wrapping_add(k)));
        }
    }

    const WRITES: bool = true;

    #[inline(always)]
    fn wrote(&mut self, addr: u16, old: u8) {
        self.log.push((addr, old));
        if let Some(r) = &mut self.reads {
            r.store(addr);
        }
    }
}

/// The routine's entry and how it is called.
struct Entry<'a> {
    pc: u16,
    acc: u8,
    max_cycles: u64,
    volatile: &'a AddrSet,
    keep: &'a AddrSet,
    limit: usize,
    t0: std::time::Instant,
}

impl Entry<'_> {
    /// One call on `m`, its events in `rec` if `rec.events`; whether it returned.
    #[inline(always)]
    fn call(&self, m: &mut Mach, rec: &mut Rec) -> bool {
        rec.ev.clear();
        rec.log.clear();
        rec.active = false;
        if let Some(r) = &mut rec.reads {
            r.epoch += 1;
        }
        let stop = observed_call(
            &mut m.cpu,
            &mut *m.ram,
            rec,
            self.pc,
            self.acc,
            self.max_cycles,
            None,
            &mut || false,
        );
        ended(&m.cpu, stop).is_none()
    }

    /// Whether the call `rec` holds loaded a volatile address.
    fn loaded_volatile(&self, rec: &Rec) -> bool {
        rec.ev
            .iter()
            .any(|&e| e & STEP == 0 && e & 1 << 16 == 0 && self.volatile.contains(e as u16))
    }

    /// The written addresses of the call `rec` holds that are not `cells`: Err if any is
    /// outside both the kept memory and the volatile addresses.
    fn new_cells(&self, rec: &Rec, cells: &AddrSet) -> Result<Vec<u32>, MaskFall> {
        let mut out = Vec::new();
        for &(a, _) in &rec.log {
            if cells.contains(a) {
                continue;
            }
            if self.keep.contains(a) {
                out.push(a as u32);
            } else if !self.volatile.contains(a) {
                return Err(MaskFall::Unsupported);
            }
        }
        Ok(out)
    }
}

/// Undo the writes of the call `rec` holds.
#[inline(always)]
fn undo(m: &mut Mach, rec: &Rec) {
    for &(a, old) in rec.log.iter().rev() {
        m.ram[a as usize] = old;
    }
}

/// The cells, the values each was seen to hold, the states to perturb and what the calls read
/// before writing.
struct Probe {
    locs: Vec<u32>,
    values: Vec<Vec<u8>>,
    samples: Vec<Mach>,
    rec: Rec,
}

/// Which of the cells `locs` a call `recs` stepped read before writing: the others cannot
/// change anything and need not be perturbed.
fn read(locs: &[u32], recs: &[&Rec]) -> Vec<bool> {
    locs.iter()
        .map(|&l| {
            l >= REG
                || recs
                    .iter()
                    .any(|r| r.reads.as_ref().is_some_and(|r| r.read[l as usize]))
        })
        .collect()
}

fn probe(
    e: &Entry,
    start: &Mach,
    extra: &[u32],
    stopped: &mut impl FnMut() -> bool,
) -> Result<Probe, MaskFall> {
    let (mut m, mut rec) = (start.clone(), Rec::reading());
    let mut seen = vec![[0u64; 4]; REG as usize + 16];
    let mark = |seen: &mut Vec<[u64; 4]>, loc: u32, v: u8| {
        seen[loc as usize][v as usize >> 6] |= 1 << (v & 63);
    };
    let (mut stored, mut list) = (AddrSet::default(), Vec::new());
    for &a in extra {
        if a < REG && !stored.contains(a as u16) {
            stored.insert(a as u16);
            list.push(a);
        }
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    let every = (PROBE / SAMPLES).max(1);
    for k in 0..PROBE {
        if stopped() {
            return Err(MaskFall::Stopped);
        }
        if m.cpu.sp != start.cpu.sp {
            return Err(MaskFall::Unsupported);
        }
        for r in REGS {
            mark(&mut seen, REG + r, m.get(REG + r));
        }
        if k % every == 0 && samples.len() < SAMPLES {
            samples.push(m.clone());
        }
        if !e.call(&mut m, &mut rec) || e.loaded_volatile(&rec) {
            return Err(MaskFall::Unsupported);
        }
        for a in e.new_cells(&rec, &stored)? {
            if !stored.contains(a as u16) {
                stored.insert(a as u16);
                list.push(a);
            }
        }
        for &(a, _) in &rec.log {
            mark(&mut seen, a as u32, m.ram[a as usize]);
        }
    }
    for &a in &list {
        mark(&mut seen, a, start.ram[a as usize]);
    }
    list.sort_unstable();
    for r in REGS {
        let s = &seen[(REG + r) as usize];
        if s.iter().map(|w| w.count_ones()).sum::<u32>() > 1 || extra.contains(&(REG + r)) {
            list.push(REG + r);
        }
    }
    let values = list
        .iter()
        .map(|&l| {
            let s = &seen[l as usize];
            (0..=255u8)
                .filter(|&v| s[v as usize >> 6] >> (v & 63) & 1 != 0)
                .collect()
        })
        .collect();
    Ok(Probe {
        locs: list,
        values,
        samples,
        rec,
    })
}

/// Bit sets over the cells: `adj[i]` holds `j` when changing cell `i` changes `j`'s next value;
/// `acts[i]` when changing it changes what the call does (its instructions and accesses).
struct Graph {
    n: usize,
    adj: Vec<Vec<u64>>,
    acts: Vec<bool>,
}

/// A digest of a call's events.
fn trace(ev: &[u32]) -> u64 {
    let mut h = Fx(ev.len() as u64);
    ev.iter().for_each(|&e| h.add(e as u64));
    h.0
}

impl Graph {
    #[inline(always)]
    fn has(&self, i: usize, j: usize) -> bool {
        self.adj[i][j >> 6] >> (j & 63) & 1 != 0
    }
}

/// The cells, the values to try for each, and whether some call reads it before writing.
#[derive(Clone, Copy)]
struct Cells<'a> {
    locs: &'a [u32],
    values: &'a [Vec<u8>],
    read: &'a [bool],
}

/// What trying cells at one sample showed: the dependences, the cells that changed what the
/// call does, and the calls run and lost.
#[derive(Default)]
struct Tried {
    deps: Vec<(usize, usize)>,
    acts: Vec<usize>,
    trials: u64,
    lost: u64,
}

impl Graph {
    /// Merge `found`, in sample order; the dependences added.
    fn merge(&mut self, found: Vec<Tried>, stats: &mut MaskStats) -> usize {
        let mut added = 0;
        for f in found {
            stats.trials += f.trials;
            stats.lost += f.lost;
            f.acts.iter().for_each(|&i| self.acts[i] = true);
            for (i, k) in f.deps {
                if !self.has(i, k) {
                    self.adj[i][k >> 6] |= 1 << (k & 63);
                    added += 1;
                }
            }
        }
        added
    }
}

/// Add to `g` what changing each cell some call reads (to up to [`TRIES`] other values of
/// `values`, chosen by `round`) at each of `samples` shows, the samples tried across cores;
/// the dependences added.
fn perturb(
    e: &Entry,
    cells: &Cells,
    samples: &[Mach],
    round: usize,
    g: &mut Graph,
    stats: &mut MaskStats,
) -> usize {
    let Cells { locs, values, read } = *cells;
    let n = locs.len();
    let graph = &*g;
    let found: Vec<Tried> = samples
        .par_iter()
        .enumerate()
        .map_init(Rec::events, |rec, (si, snap)| {
            let mut out = Tried::default();
            let mut base = snap.clone();
            if !e.call(&mut base, rec) {
                return out;
            }
            let did = trace(&rec.ev);
            let next: Vec<u8> = locs.iter().map(|&l| base.get(l)).collect();
            let mut m = base;
            undo(&mut m, rec);
            m.cpu = snap.cpu.clone();
            for i in 0..n {
                let (vs, cur) = (&values[i], snap.get(locs[i]));
                if vs.len() < 2 || !read[i] {
                    continue;
                }
                let (mut j, mut tried) = ((si + round * samples.len()) * TRIES % vs.len(), 0);
                for _ in 0..vs.len() {
                    if tried == TRIES {
                        break;
                    }
                    let v = vs[j];
                    j = (j + 1) % vs.len();
                    if v == cur {
                        continue;
                    }
                    tried += 1;
                    m.put(locs[i], v);
                    out.trials += 1;
                    if e.call(&mut m, rec) {
                        if trace(&rec.ev) != did && !graph.acts[i] {
                            out.acts.push(i);
                        }
                        for k in (0..n).filter(|&k| k != i) {
                            if m.get(locs[k]) != next[k] && !graph.has(i, k) {
                                out.deps.push((i, k));
                            }
                        }
                    } else {
                        out.lost += 1;
                    }
                    undo(&mut m, rec);
                    m.cpu = snap.cpu.clone();
                    m.put(locs[i], cur);
                }
            }
            out
        })
        .collect();
    g.merge(found, stats)
}

/// Whether giving each of `cells` every one of its `values` at each of `samples` changes
/// what the call does, marked in `g`, the samples tried across cores in fixed chunks; the
/// cells that do.
fn act(
    e: &Entry,
    locs: &[u32],
    values: &[Vec<u8>],
    samples: &[Mach],
    cells: &[usize],
    g: &mut Graph,
    stats: &mut MaskStats,
) -> usize {
    let before = g.acts.iter().filter(|&&a| a).count();
    for chunk in samples.chunks(CHUNK) {
        let graph = &*g;
        let found: Vec<Tried> = chunk
            .par_iter()
            .map_init(Rec::events, |rec, snap| {
                let mut out = Tried::default();
                let mut m = snap.clone();
                if !e.call(&mut m, rec) {
                    return out;
                }
                let did = trace(&rec.ev);
                undo(&mut m, rec);
                m.cpu = snap.cpu.clone();
                for &i in cells.iter().filter(|&&i| !graph.acts[i]) {
                    let cur = snap.get(locs[i]);
                    for &v in values[i].iter().filter(|&&v| v != cur) {
                        m.put(locs[i], v);
                        out.trials += 1;
                        let changed = e.call(&mut m, rec) && trace(&rec.ev) != did;
                        undo(&mut m, rec);
                        m.cpu = snap.cpu.clone();
                        m.put(locs[i], cur);
                        if changed {
                            out.acts.push(i);
                            break;
                        }
                    }
                }
                out
            })
            .collect();
        g.merge(found, stats);
    }
    g.acts.iter().filter(|&&a| a).count() - before
}

/// The strongly connected groups of `g`, each after every group it depends on.
fn groups(g: &Graph) -> Vec<Vec<usize>> {
    struct T<'a> {
        g: &'a Graph,
        index: Vec<u32>,
        low: Vec<u32>,
        on: Vec<bool>,
        stack: Vec<usize>,
        next: u32,
        out: Vec<Vec<usize>>,
    }
    fn visit(t: &mut T, v: usize) {
        t.index[v] = t.next;
        t.low[v] = t.next;
        t.next += 1;
        t.stack.push(v);
        t.on[v] = true;
        for w in 0..t.g.n {
            if !t.g.has(v, w) {
                continue;
            }
            if t.index[w] == u32::MAX {
                visit(t, w);
                t.low[v] = t.low[v].min(t.low[w]);
            } else if t.on[w] {
                t.low[v] = t.low[v].min(t.index[w]);
            }
        }
        if t.low[v] == t.index[v] {
            let mut c = Vec::new();
            while let Some(w) = t.stack.pop() {
                t.on[w] = false;
                c.push(w);
                if w == v {
                    break;
                }
            }
            c.sort_unstable();
            t.out.push(c);
        }
    }
    let n = g.n;
    let mut t = T {
        g,
        index: vec![u32::MAX; n],
        low: vec![0; n],
        on: vec![false; n],
        stack: Vec::new(),
        next: 0,
        out: Vec::new(),
    };
    for v in 0..n {
        if t.index[v] == u32::MAX {
            visit(&mut t, v);
        }
    }
    t.out.reverse();
    t.out
}

/// The calls stepped from the start: each call's cells, the events of every call run, and,
/// once [`Window::repeat`] found it, the kept cells' tail and period.
struct Window {
    n: usize,
    locs: Vec<u32>,
    start: Mach,
    rows: Vec<u8>,
    tail: usize,
    period: usize,
    accesses: Keys,
    edges: Keys,
    m: Mach,
    rec: Rec,
    calls: Classes,
    cells: AddrSet,
    fixed: Vec<u32>,
}

impl Window {
    fn new(start: &Mach, locs: &[u32]) -> Self {
        let mut cells = AddrSet::default();
        locs.iter()
            .filter(|&&l| l < REG)
            .for_each(|&l| cells.insert(l as u16));
        let fixed = REGS
            .iter()
            .map(|&r| REG + r)
            .filter(|l| !locs.contains(l))
            .collect();
        let rec = Rec::reading();
        let mut w = Window {
            n: locs.len(),
            locs: locs.to_vec(),
            start: start.clone(),
            rows: Vec::new(),
            tail: 0,
            period: 0,
            accesses: Keys::new(1 << 17),
            edges: Keys::new(1 << 16),
            m: start.clone(),
            rec,
            calls: Classes::default(),
            cells,
            fixed,
        };
        w.rows.extend(locs.iter().map(|&l| w.m.get(l)));
        w
    }

    #[inline(always)]
    fn row(&self, t: usize) -> &[u8] {
        &self.rows[t * self.n..(t + 1) * self.n]
    }

    /// The calls whose entry states are held.
    #[inline(always)]
    fn held(&self) -> usize {
        self.rows.len() / self.n
    }

    /// The call stepped whose kept cells are those of call `t`.
    #[inline(always)]
    fn red(&self, t: u64) -> usize {
        let end = (self.tail + self.period) as u64;
        if t < end {
            t as usize
        } else {
            self.tail + ((t - self.tail as u64) % self.period as u64) as usize
        }
    }

    /// Run one more call; the cells it stored or the registers it left that are not among
    /// the cells.
    fn more(&mut self, e: &Entry) -> Result<Vec<u32>, MaskFall> {
        if !e.call(&mut self.m, &mut self.rec) || self.m.cpu.sp != self.start.cpu.sp {
            return Err(MaskFall::Unsupported);
        }
        let new = self.calls.intern(&self.rec.ev).1;
        if new
            && tally(
                &self.rec.ev,
                &mut self.accesses,
                &mut self.edges,
                e.volatile,
            )
        {
            return Err(MaskFall::Unsupported);
        }
        let mut grew = e.new_cells(&self.rec, &self.cells)?;
        grew.extend(
            self.fixed
                .iter()
                .filter(|&&l| self.m.get(l) != self.start.get(l)),
        );
        let row: Vec<u8> = self.locs.iter().map(|&l| self.m.get(l)).collect();
        self.rows.extend(row);
        Ok(grew)
    }

    /// Step on to call `upto` (within the limits [`Window::repeat`] keeps); the cells not among
    /// them a call stored or left.
    fn grow(
        &mut self,
        e: &Entry,
        upto: usize,
        stopped: &mut impl FnMut() -> bool,
    ) -> Result<Vec<u32>, MaskFall> {
        if upto > WINDOW.min(e.limit) {
            return Err(MaskFall::Long);
        }
        while self.held() <= upto {
            if stopped() {
                return Err(MaskFall::Stopped);
            }
            let grew = self.more(e)?;
            if !grew.is_empty() {
                return Ok(grew);
            }
        }
        Ok(Vec::new())
    }

    /// Find the first repeat of the `kept` cells, stepping on as needed up to call `budget`:
    /// None if it is not found by then, else the cells not among them a call stored or left.
    fn repeat(
        &mut self,
        e: &Entry,
        kept: &[usize],
        budget: usize,
        stopped: &mut impl FnMut() -> bool,
    ) -> Result<Option<Vec<u32>>, MaskFall> {
        let n = self.n;
        let locs = &self.locs;
        let ram: Vec<usize> = match kept.iter().any(|&i| locs[i] >= REG) {
            true => kept.iter().copied().filter(|&i| locs[i] < REG).collect(),
            false => Vec::new(),
        };
        let mut maps: [(FxMap<u64, u32>, Vec<u32>); 2] = Default::default();
        let same = |rows: &[u8], a: usize, b: usize, cols: &[usize]| {
            cols.iter().all(|&i| rows[a * n + i] == rows[b * n + i])
        };
        for t in 0.. {
            if t > WINDOW.min(e.limit) {
                return Err(MaskFall::Long);
            }
            if t > budget {
                return Ok(None);
            }
            while self.held() <= t {
                if stopped() {
                    return Err(MaskFall::Stopped);
                }
                let grew = self.more(e)?;
                if !grew.is_empty() {
                    return Ok(Some(grew));
                }
            }
            if kept.is_empty() && t == 1 {
                (self.tail, self.period) = (0, 1);
                return Ok(Some(Vec::new()));
            }
            for (k, cols) in [&ram, kept].into_iter().enumerate() {
                if cols.is_empty() {
                    continue;
                }
                let mut h = Fx(0x243F_6A88_85A3_08D3 ^ k as u64);
                cols.iter()
                    .for_each(|&i| h.add(self.rows[t * n + i] as u64));
                let (first, chain) = &mut maps[k];
                let mut at = first.get(&h.0).copied().unwrap_or(u32::MAX);
                while at != u32::MAX {
                    if same(&self.rows, at as usize, t, cols) {
                        if k == 0 && !same(&self.rows, at as usize, t, kept) {
                            return Err(MaskFall::Unsupported);
                        }
                        if k == 1 {
                            self.tail = at as usize;
                            self.period = t - at as usize;
                            return Ok(Some(Vec::new()));
                        }
                    }
                    at = chain[at as usize];
                }
                chain.push(first.insert(h.0, t as u32).unwrap_or(u32::MAX));
            }
        }
        unreachable!()
    }
    /// The values each cell held over the calls held, ascending.
    fn values(&self) -> Vec<Vec<u8>> {
        (0..self.n)
            .map(|i| {
                let mut seen = [false; 256];
                (0..self.held()).for_each(|t| seen[self.rows[t * self.n + i] as usize] = true);
                (0..=255u8).filter(|&v| seen[v as usize]).collect()
            })
            .collect()
    }
}

/// A masked group followed on its own: `x[t]` its own state (an index into `states`) and
/// `sit[t]` its parents' values (an index into `sits`) at call `t`, over its tail and period.
#[derive(Clone)]
struct Sink {
    cells: Vec<usize>,
    /// Its parents among the kept cells, and among earlier masked groups' cells (the group
    /// and the place in its cells).
    kept: Vec<usize>,
    masked: Vec<(usize, usize)>,
    states: Vec<Vec<u8>>,
    xi: FxMap<Vec<u8>, u32>,
    sits: FxMap<Box<[u8]>, u32>,
    sit: Vec<u32>,
    x: Vec<u32>,
    tail: usize,
    period: usize,
    /// Its transitions by (own state, parents' values), and the call each was learned at.
    table: FxMap<u64, (u32, u64)>,
}

impl Sink {
    #[inline(always)]
    fn red(&self, t: u64) -> usize {
        let end = (self.tail + self.period) as u64;
        if t < end || self.period == 0 {
            t as usize
        } else {
            self.tail + ((t - self.tail as u64) % self.period as u64) as usize
        }
    }

    /// Its (own state, parents' values) at call `t`.
    #[inline(always)]
    fn pair(&self, t: u64) -> u64 {
        let r = self.red(t);
        (self.x[r] as u64) << 32 | self.sit[r] as u64
    }

    fn own(&mut self, v: Vec<u8>) -> u32 {
        if let Some(&i) = self.xi.get(&v) {
            return i;
        }
        let i = self.states.len() as u32;
        self.xi.insert(v.clone(), i);
        self.states.push(v);
        i
    }
}

/// The parents' values of `s` at call `t`, from `w` and the `earlier` masked groups.
fn situation(s: &mut Sink, w: &Window, earlier: &[Sink], t: u64, buf: &mut Vec<u8>) -> u32 {
    buf.clear();
    let r = w.row(w.red(t));
    buf.extend(s.kept.iter().map(|&c| r[c]));
    for &(g, k) in &s.masked {
        let o = &earlier[g];
        buf.push(o.states[o.x[o.red(t)] as usize][k]);
    }
    if let Some(&i) = s.sits.get(&buf[..]) {
        return i;
    }
    let i = s.sits.len() as u32;
    s.sits.insert(buf.clone().into_boxed_slice(), i);
    i
}

/// The state the calls reach at call `t`, as `w` and the `sinks` predict it.
fn state_at(w: &Window, sinks: &[Sink], t: u64) -> Mach {
    let mut m = w.start.clone();
    fill(&mut m, w, sinks, t);
    m
}

/// Make `m`, a state that differs from `start` only in the cells and in volatile memory, the
/// state at call `t` ([`state_at`]): a call stepped as it was, a later one by the kept cells'
/// cycle and the followed groups.
fn fill(m: &mut Mach, w: &Window, sinks: &[Sink], t: u64) {
    let locs = &w.locs;
    m.cpu = w.start.cpu.clone();
    let r = match t < w.held() as u64 {
        true => t as usize,
        false => w.red(t),
    };
    for (i, &v) in w.row(r).iter().enumerate() {
        m.put(locs[i], v);
    }
    for s in sinks {
        let own = &s.states[s.x[s.red(t)] as usize];
        for (k, &c) in s.cells.iter().enumerate() {
            m.put(locs[c], own[k]);
        }
    }
}

/// What [`follow`] found wrong: the calls whose states share a masked group's own state
/// and parents' values but lead to different states.
enum Odd {
    Conflict(u64, u64),
}

/// Follow the masked group of `cells` with parents `parents` over its base: the kept cells'
/// cycle and those of the `earlier` masked groups it reads.
fn follow(
    e: &Entry,
    w: &Window,
    earlier: &[Sink],
    owner: &[usize],
    cells: Vec<usize>,
    parents: &[usize],
    stats: &mut MaskStats,
) -> Result<Result<Sink, Odd>, MaskFall> {
    let stepped = w.tail + w.period;
    let mut s = Sink {
        kept: parents
            .iter()
            .copied()
            .filter(|&p| owner[p] == usize::MAX)
            .collect(),
        masked: Vec::new(),
        cells,
        states: Vec::new(),
        xi: FxMap::default(),
        sits: FxMap::default(),
        sit: Vec::new(),
        x: Vec::new(),
        tail: 0,
        period: 0,
        table: FxMap::default(),
    };
    let (mut tb, mut pb) = (w.tail as u128, w.period as u128);
    for &p in parents.iter().filter(|&&p| owner[p] != usize::MAX) {
        let o = &earlier[owner[p]];
        s.masked
            .push((owner[p], o.cells.iter().position(|&c| c == p).unwrap_or(0)));
        tb = tb.max(o.tail as u128);
        pb = pb / gcd(pb, o.period as u128) * o.period as u128;
    }
    if tb + pb > CHAIN as u128 {
        return Err(MaskFall::Chain);
    }
    let (tb, pb) = (tb as usize, pb as usize);
    let mut buf = Vec::new();
    for t in 0..=stepped {
        let own = s.cells.iter().map(|&c| w.row(t)[c]).collect();
        let x = s.own(own);
        s.x.push(x);
        let si = situation(&mut s, w, earlier, t as u64, &mut buf);
        s.sit.push(si);
    }
    for t in w.tail..stepped {
        let key = (s.x[t] as u64) << 32 | s.sit[t] as u64;
        let (to, at) = *s.table.entry(key).or_insert((s.x[t + 1], t as u64));
        if to != s.x[t + 1] {
            return Ok(Err(Odd::Conflict(at, t as u64)));
        }
    }
    let (locs, mut rec, mut m) = (&w.locs, Rec::default(), w.start.clone());
    let mut aligned: FxMap<u32, usize> = FxMap::default();
    let mut t = tb.min(stepped);
    let (k1, k2) = loop {
        if t >= tb && (t - tb) % pb == 0 {
            let k = (t - tb) / pb;
            if let Some(&k1) = aligned.get(&s.x[t]) {
                break (k1, k);
            }
            aligned.insert(s.x[t], k);
        }
        if s.x.len() == t + 1 {
            let key = (s.x[t] as u64) << 32 | s.sit[t] as u64;
            let nx = match s.table.get(&key) {
                Some(&(v, _)) => v,
                None => {
                    fill(&mut m, w, earlier, t as u64);
                    for (c, &v) in s.cells.iter().zip(&s.states[s.x[t] as usize]) {
                        m.put(locs[*c], v);
                    }
                    stats.table += 1;
                    if !e.call(&mut m, &mut rec) || !e.new_cells(&rec, &w.cells)?.is_empty() {
                        return Err(MaskFall::Verify);
                    }
                    let v = s.own(s.cells.iter().map(|&c| m.get(locs[c])).collect());
                    s.table.insert(key, (v, t as u64));
                    v
                }
            };
            s.x.push(nx);
            let si = situation(&mut s, w, earlier, t as u64 + 1, &mut buf);
            s.sit.push(si);
            if s.x.len() > CHAIN {
                return Err(MaskFall::Chain);
            }
        }
        t += 1;
    };
    let period = (k2 - k1) * pb;
    let mut tail = tb + k1 * pb;
    while tail > tb && s.x[tail - 1] == s.x[tail - 1 + period] {
        tail -= 1;
    }
    s.x.truncate(tail + period);
    s.sit.truncate(tail + period);
    s.tail = tail;
    s.period = period;
    Ok(Ok(s))
}

/// The cells that change the next state of `members` between the states `sa` and `sb`,
/// which share their own state and parents' values while `sa` leads to `next` (values of
/// `members`): each cell that differs, set alone to its value in `sb` in `sa`, whose change
/// moves them; if none does, a set of them that does from which no cell can be left out.
fn missed(
    e: &Entry,
    locs: &[u32],
    members: &[usize],
    sa: &Mach,
    sb: &Mach,
    next: &[u8],
    stats: &mut MaskStats,
) -> Vec<(usize, usize)> {
    let differ: Vec<usize> = (0..locs.len())
        .filter(|&c| sa.get(locs[c]) != sb.get(locs[c]) && !members.contains(&c))
        .collect();
    let mut rec = Rec::default();
    let mut moved = |set: &[usize], stats: &mut MaskStats| -> Vec<usize> {
        let mut m = sa.clone();
        set.iter().for_each(|&c| m.put(locs[c], sb.get(locs[c])));
        stats.trials += 1;
        if !e.call(&mut m, &mut rec) {
            return Vec::new();
        }
        members
            .iter()
            .zip(next)
            .filter(|&(&i, &v)| m.get(locs[i]) != v)
            .map(|(&i, _)| i)
            .collect()
    };
    let mut found = Vec::new();
    for &c in &differ {
        found.extend(moved(&[c], stats).into_iter().map(|i| (c, i)));
    }
    if found.is_empty() {
        let mut set = differ.clone();
        let mut k = 0;
        while k < set.len() {
            let mut less = set.clone();
            less.remove(k);
            if moved(&less, stats).is_empty() {
                k += 1;
            } else {
                set = less;
            }
        }
        let to = moved(&set, stats);
        for &c in &set {
            found.extend(to.iter().map(|&i| (c, i)));
        }
    }
    note!(
        e.t0,
        "{:x?}: {} cells differ, {:x?} move it",
        members.iter().map(|&i| locs[i]).collect::<Vec<_>>(),
        differ.len(),
        found.iter().map(|&(c, _)| locs[c]).collect::<Vec<_>>()
    );
    if found.is_empty() {
        found = differ.iter().map(|&c| (c, members[0])).collect();
    }
    found
}

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The tail and period of the first repeat of the cells `cols` over the calls `w` holds.
fn first_repeat(w: &Window, cols: &[usize]) -> Option<(usize, usize)> {
    let mut first: FxMap<u64, u32> = FxMap::default();
    let mut chain: Vec<u32> = Vec::with_capacity(w.held());
    for t in 0..w.held() {
        let r = w.row(t);
        let mut h = Fx(0x243F_6A88_85A3_08D3);
        cols.iter().for_each(|&i| h.add(r[i] as u64));
        let mut at = first.get(&h.0).copied().unwrap_or(u32::MAX);
        while at != u32::MAX {
            let o = w.row(at as usize);
            if cols.iter().all(|&i| o[i] == r[i]) {
                return Some((at as usize, t - at as usize));
            }
            at = chain[at as usize];
        }
        chain.push(first.insert(h.0, t as u32).unwrap_or(u32::MAX));
    }
    None
}

/// The distinct values of the cells `cols` over the calls `w` holds.
fn distinct(w: &Window, cols: &[usize]) -> u32 {
    let mut s: crate::taint::FxSet<u128> = Default::default();
    for t in 0..w.held() {
        let r = w.row(t);
        let (mut a, mut b) = (Fx(0x243F_6A88_85A3_08D3), Fx(0x1319_8A2E_0370_7344));
        for &c in cols {
            a.add(r[c] as u64);
            b.add(r[c] as u64 ^ 0xA409_3822_299F_31D0);
        }
        s.insert((a.0 as u128) << 64 | b.0 as u128);
    }
    s.len() as u32
}

/// The groups' entries in [`MaskStats::groups`], counted over the calls `w` holds.
fn describe(
    locs: &[u32],
    g: &Graph,
    comps: &[Vec<usize>],
    masked: &[bool],
    w: &Window,
) -> Vec<MaskGroup> {
    let nc = comps.len();
    let mut of = vec![0usize; g.n];
    for (c, members) in comps.iter().enumerate() {
        members.iter().for_each(|&i| of[i] = c);
    }
    let mut up: Vec<Vec<bool>> = vec![vec![false; nc]; nc];
    for c in 0..nc {
        for &i in &comps[c] {
            for (j, &p) in of.iter().enumerate() {
                if g.has(j, i) && p != c {
                    up[c][p] = true;
                    let anc = up[p].clone();
                    up[c].iter_mut().zip(anc).for_each(|(a, b)| *a |= b);
                }
            }
        }
    }
    (0..nc)
        .into_par_iter()
        .map(|c| {
            let mut parents: Vec<u32> = (0..g.n)
                .filter(|&j| of[j] != c && comps[c].iter().any(|&i| g.has(j, i)))
                .map(|j| locs[j])
                .collect();
            parents.sort_unstable();
            let mut with = comps[c].clone();
            (0..nc)
                .filter(|&a| up[c][a])
                .for_each(|a| with.extend(&comps[a]));
            MaskGroup {
                cells: comps[c].iter().map(|&i| locs[i]).collect(),
                parents,
                sink: masked[c],
                alone: distinct(w, &comps[c]),
                with: distinct(w, &with),
                read_by: (0..nc).filter(|&d| up[d][c]).count() as u32,
                acts: comps[c].iter().any(|&i| g.acts[i]),
                ..MaskGroup::default()
            }
        })
        .collect()
}

/// The groups of `g`, which of them are masked, and the cells kept. Masked are the groups no
/// kept group reads: those nothing reads, and, with `w`, those whose readers are all masked
/// and whose cells with those of every group they depend on repeat, over the calls `w` holds,
/// with more than [`SPREAD`] times the period of the groups they depend on, or not at all.
fn split(g: &Graph, w: Option<&Window>) -> (Vec<Vec<usize>>, Vec<bool>, Vec<usize>) {
    let comps = groups(g);
    let mut of = vec![0usize; g.n];
    for (c, members) in comps.iter().enumerate() {
        members.iter().for_each(|&i| of[i] = c);
    }
    let mut up: Vec<Vec<usize>> = Vec::with_capacity(comps.len());
    for (c, members) in comps.iter().enumerate() {
        let mut cells: Vec<usize> = members.clone();
        for j in (0..g.n).filter(|&j| of[j] != c && members.iter().any(|&i| g.has(j, i))) {
            cells.extend(&up[of[j]]);
        }
        cells.sort_unstable();
        cells.dedup();
        up.push(cells);
    }
    let readers: Vec<Vec<usize>> = (0..comps.len())
        .map(|c| {
            (0..g.n)
                .filter(|&j| of[j] != c && comps[c].iter().any(|&i| g.has(i, j)))
                .map(|j| of[j])
                .collect()
        })
        .collect();
    let spread: Vec<bool> = match w {
        Some(w) => (0..comps.len())
            .into_par_iter()
            .map(|c| {
                if readers[c].is_empty() {
                    return true;
                }
                let anc: Vec<usize> = up[c]
                    .iter()
                    .copied()
                    .filter(|i| !comps[c].contains(i))
                    .collect();
                match (first_repeat(w, &anc), first_repeat(w, &up[c])) {
                    (Some((_, pa)), Some((_, pg))) => pg > pa * SPREAD,
                    (Some(_), None) => true,
                    _ => false,
                }
            })
            .collect(),
        None => vec![false; comps.len()],
    };
    let mut masked = vec![false; comps.len()];
    for c in (0..comps.len()).rev() {
        masked[c] = readers[c].is_empty() || readers[c].iter().all(|&d| masked[d]) && spread[c];
    }
    let kept = (0..g.n).filter(|&i| !masked[of[i]]).collect();
    (comps, masked, kept)
}

fn solve(
    e: &Entry,
    start: &Mach,
    stopped: &mut impl FnMut() -> bool,
    stats: &mut MaskStats,
) -> Result<Orbit, MaskFall> {
    let mut extra: Vec<u32> = Vec::new();
    let mut retries = 0;
    'attempt: for _ in 0..ATTEMPTS {
        stats.attempts += 1;
        let p = probe(e, start, &extra, stopped)?;
        stats.probe += PROBE as u64;
        let n = p.locs.len();
        let mut g = Graph {
            n,
            adj: vec![vec![0u64; n.div_ceil(64)]; n],
            acts: vec![false; n],
        };
        let first = read(&p.locs, &[&p.rec]);
        let cells = Cells {
            locs: &p.locs,
            values: &p.values,
            read: &first,
        };
        perturb(e, &cells, &p.samples, 0, &mut g, stats);
        note!(e.t0, "probe: {} cells, {} trials", n, stats.trials);
        let mut w = Window::new(start, &p.locs);
        let (mut cache, mut tried) = (Followed::default(), vec![false; n]);
        let (mut round, mut stepped, mut budget) = (1, false, BUDGET);
        loop {
            let (comps, masked, kept) = split(&g, stepped.then_some(&w));
            stats.cells = n as u32;
            stats.kept = kept.len() as u32;
            let Some(grew) = w.repeat(e, &kept, budget, stopped)? else {
                note!(
                    e.t0,
                    "no repeat of {} kept cells by call {budget}",
                    kept.len()
                );
                stepped = true;
                budget *= 2;
                continue;
            };
            if !grew.is_empty() {
                extra.extend(p.locs.iter().copied().chain(grew));
                extra.sort_unstable();
                extra.dedup();
                continue 'attempt;
            }
            stats.stepped = w.held() as u64;
            stats.tail = w.tail as u64;
            stats.period = w.period as u64;
            note!(
                e.t0,
                "stepped {}: {} kept of {n}, tail {} period {}",
                w.held(),
                kept.len(),
                w.tail,
                w.period
            );
            if !stepped {
                stepped = true;
                continue;
            }
            if round <= ROUNDS {
                let span = w.held() - 1;
                let samples: Vec<Mach> = (0..SAMPLES)
                    .map(|k| {
                        let t = (2 * k + 1) * span / (2 * SAMPLES);
                        state_at(&w, &[], t as u64)
                    })
                    .collect();
                let (read, values) = (read(&p.locs, &[&p.rec, &w.rec]), w.values());
                let cells = Cells {
                    locs: &p.locs,
                    values: &values,
                    read: &read,
                };
                let added = perturb(e, &cells, &samples, round, &mut g, stats);
                note!(
                    e.t0,
                    "round {round}: {added} dependences added, {} trials",
                    stats.trials
                );
                round = if added > 0 { round + 1 } else { ROUNDS + 1 };
                if added > 0 {
                    continue;
                }
            }
            let read = read(&p.locs, &[&p.rec, &w.rec]);
            let idle: Vec<usize> = (0..comps.len())
                .filter(|&c| masked[c] && !comps[c].iter().any(|&i| g.acts[i]))
                .flat_map(|c| comps[c].clone())
                .filter(|&i| !tried[i] && read[i])
                .collect();
            if !idle.is_empty() {
                let wv = w.values();
                let values: Vec<Vec<u8>> = (0..n)
                    .map(|i| {
                        let mut v = [p.values[i].clone(), wv[i].clone()].concat();
                        v.sort_unstable();
                        v.dedup();
                        v
                    })
                    .collect();
                let span = w.held() - 1;
                let samples: Vec<Mach> = (0..SAMPLES)
                    .map(|k| state_at(&w, &[], ((2 * k + 1) * span / (2 * SAMPLES)) as u64))
                    .collect();
                let acting = act(e, &p.locs, &values, &samples, &idle, &mut g, stats);
                idle.iter().for_each(|&i| tried[i] = true);
                note!(
                    e.t0,
                    "{} idle cells tried with every value: {acting} act",
                    idle.len()
                );
                continue;
            }
            match finish(e, &g, &comps, &masked, &mut w, &mut cache, stats)? {
                Ok(o) => return Ok(o),
                Err(edges) => {
                    retries += 1;
                    if retries > RETRIES {
                        return Err(MaskFall::Conflict);
                    }
                    let mut added = 0;
                    for (i, j) in edges {
                        added += !g.has(i, j) as u32;
                        g.adj[i][j >> 6] |= 1 << (j & 63);
                    }
                    stats.merged += added;
                    note!(e.t0, "retry {retries}: {added} dependences added");
                    if added == 0 {
                        let upto = 2 * w.held();
                        note!(e.t0, "nothing learned: stepping on to call {upto}");
                        let grew = w.grow(e, upto, stopped)?;
                        if !grew.is_empty() {
                            extra.extend(p.locs.iter().copied().chain(grew));
                            extra.sort_unstable();
                            extra.dedup();
                            continue 'attempt;
                        }
                        round = 1;
                    }
                }
            }
        }
    }
    Err(MaskFall::Grew)
}

/// Masked groups followed before, by their cells, their parents, which of those are masked,
/// and the kept cells' tail and period.
type Followed = FxMap<(Vec<usize>, Vec<usize>, Vec<bool>, usize, usize), Sink>;

fn finish(
    e: &Entry,
    g: &Graph,
    comps: &[Vec<usize>],
    masked: &[bool],
    w: &mut Window,
    cache: &mut Followed,
    stats: &mut MaskStats,
) -> Result<Result<Orbit, Vec<(usize, usize)>>, MaskFall> {
    let locs = w.locs.clone();
    let locs = &locs[..];
    stats.groups = describe(locs, g, comps, masked, w);
    note!(e.t0, "described {} groups", comps.len());
    let mut changed = vec![false; g.n];
    let stepped = (w.tail + w.period) as u64;
    let mut owner = vec![usize::MAX; g.n];
    let mut sinks: Vec<Sink> = Vec::new();
    let mut index = Vec::new();
    let (mut tail, mut period) = (w.tail as u128, w.period as u128);
    let (mut more, mut bad) = (Vec::new(), vec![false; g.n]);
    let mut of = vec![0usize; g.n];
    for (c, members) in comps.iter().enumerate() {
        members.iter().for_each(|&i| of[i] = c);
    }
    let mut needed = vec![false; comps.len()];
    for c in (0..comps.len()).rev() {
        let read =
            (0..g.n).any(|j| needed[of[j]] && comps[c].iter().any(|&i| of[j] != c && g.has(i, j)));
        needed[c] = masked[c] && (read || comps[c].iter().any(|&i| g.acts[i]));
    }
    let mut whole_known = true;
    for (c, members) in comps.iter().enumerate() {
        if !masked[c] {
            continue;
        }
        let parents: Vec<usize> = (0..g.n)
            .filter(|&j| !members.contains(&j) && members.iter().any(|&i| g.has(j, i)))
            .collect();
        if !needed[c] {
            let fixed = parents.is_empty() && distinct(w, members) == 1;
            whole_known &= fixed || members.iter().all(|&i| locs[i] >= REG);
            continue;
        }
        if parents.iter().any(|&j| bad[j]) {
            members.iter().for_each(|&i| bad[i] = true);
            continue;
        }
        let owned = parents.iter().map(|&j| owner[j] != usize::MAX).collect();
        let key = (members.clone(), parents.clone(), owned, w.tail, w.period);
        let held = match cache.get(&key) {
            Some(s) if !parents.iter().any(|&j| changed[j]) => {
                let mut s = s.clone();
                for (k, &j) in parents
                    .iter()
                    .filter(|&&j| owner[j] != usize::MAX)
                    .enumerate()
                {
                    s.masked[k].0 = owner[j];
                }
                Some(s)
            }
            _ => None,
        };
        if held.is_none() {
            members.iter().for_each(|&i| changed[i] = true);
        }
        let s = match held.map_or_else(
            || follow(e, w, &sinks, &owner, members.clone(), &parents, stats),
            |s| Ok(Ok(s)),
        )? {
            Ok(s) => {
                cache.insert(key, s.clone());
                s
            }
            Err(Odd::Conflict(a, b)) => {
                let (sa, sb) = (state_at(w, &sinks, a), state_at(w, &sinks, b));
                let next: Vec<u8> = members.iter().map(|&i| w.row(a as usize + 1)[i]).collect();
                more.extend(missed(e, locs, members, &sa, &sb, &next, stats));
                members.iter().for_each(|&i| bad[i] = true);
                continue;
            }
        };
        note!(
            e.t0,
            "masked {:x?}: {} states, tail {} period {}; {} table runs",
            members.iter().map(|&i| locs[i]).collect::<Vec<_>>(),
            s.states.len(),
            s.tail,
            s.period,
            stats.table
        );
        let regs = members.iter().filter(|&&i| locs[i] >= REG).count();
        if regs == 0 {
            tail = tail.max(s.tail as u128);
            period = period / gcd(period, s.period as u128) * s.period as u128;
        } else if regs < members.len() {
            return Err(MaskFall::Unsupported);
        }
        let info = &mut stats.groups[c];
        info.states = s.states.len() as u32;
        info.tail = s.tail as u64;
        info.period = s.period as u64;
        members.iter().for_each(|&i| owner[i] = sinks.len());
        index.push(c);
        sinks.push(s);
    }
    if !more.is_empty() {
        return Ok(Err(more));
    }
    let mut checked = vec![true; g.n];
    for (c, members) in comps.iter().enumerate() {
        for &i in members {
            checked[i] = !masked[c] || owner[i] != usize::MAX;
        }
    }
    let span = tail + period;
    if whole_known && span > e.limit as u128 {
        return Err(MaskFall::Long);
    }
    stats.whole = whole_known.then_some(span as u64);
    let whole = span.min(1 << 62) as u64;
    let mut covered: Vec<crate::taint::FxSet<u64>> = sinks
        .iter()
        .map(|s| (0..stepped).map(|t| s.pair(t)).collect())
        .collect();
    let mut runs = Vec::new();
    for j in 0..sinks.len() {
        if !sinks[j].cells.iter().any(|&i| g.acts[i]) {
            continue;
        }
        let end = (sinks[j].tail + sinks[j].period) as u64;
        for t in stepped..end.max(stepped) {
            if covered[j].contains(&sinks[j].pair(t)) {
                continue;
            }
            runs.push(t);
            for (s, c) in sinks.iter().zip(covered.iter_mut()) {
                c.insert(s.pair(t));
            }
        }
    }
    stats.situations += runs.len() as u64;
    let ran: Vec<Result<Vec<Vec<u32>>, MaskFall>> = runs
        .par_chunks(RUNS)
        .map_init(
            || (Rec::events(), w.start.clone()),
            |(rec, m), ts| {
                let mut calls = Classes::default();
                let mut out = Vec::new();
                for &t in ts {
                    fill(m, w, &sinks, t);
                    if !e.call(m, rec) || !e.new_cells(rec, &w.cells)?.is_empty() {
                        return Err(MaskFall::Verify);
                    }
                    if calls.intern(&rec.ev).1 {
                        out.push(rec.ev.clone());
                    }
                }
                Ok(out)
            },
        )
        .collect();
    let mut calls = Classes::default();
    for evs in ran {
        for ev in evs? {
            if calls.intern(&ev).1 && tally(&ev, &mut w.accesses, &mut w.edges, e.volatile) {
                return Err(MaskFall::Unsupported);
            }
        }
    }
    let mut rec = Rec::events();
    note!(
        e.t0,
        "situations: {} calls; whole {:?}",
        stats.situations,
        stats.whole
    );
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ whole;
    for k in 0..STRETCHES {
        let t = if k == 0 {
            whole.saturating_sub(STRETCH)
        } else {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) % whole.max(1)
        };
        let mut m = state_at(w, &sinks, t);
        for j in 0..STRETCH {
            let u = t + j;
            let want = state_at(w, &sinks, u);
            let wrong: Vec<usize> = (0..locs.len())
                .filter(|&i| checked[i] && want.get(locs[i]) != m.get(locs[i]))
                .collect();
            if !wrong.is_empty() {
                note!(
                    e.t0,
                    "call {u}: cells {:x?} not as predicted",
                    wrong.iter().map(|&i| locs[i]).collect::<Vec<_>>()
                );
                if j == 0 {
                    return Err(MaskFall::Verify);
                }
                return Ok(Err(learn(e, w, &sinks, &owner, &wrong, u - 1, stats)));
            }
            stats.verified += 1;
            if !e.call(&mut m, &mut rec)
                || !e.new_cells(&rec, &w.cells)?.is_empty()
                || !within(&rec.ev, &w.accesses, &w.edges)
            {
                note!(e.t0, "call {u}: an access or edge outside the sets");
                return Err(MaskFall::Verify);
            }
        }
    }
    Ok(Ok(Orbit {
        end: End::Closed,
        states: stats.whole.unwrap_or(0) as usize,
        accesses: w.accesses.clone().sorted(),
        edges: w.edges.clone().sorted(),
    }))
}

/// The dependences that explain why the cells `wrong` of the call after `u`, from the state
/// `prev` at `u`, are not those of `want`: against the call at which the transition the
/// prediction used was learned.
fn learn(
    e: &Entry,
    w: &Window,
    sinks: &[Sink],
    owner: &[usize],
    wrong: &[usize],
    u: u64,
    stats: &mut MaskStats,
) -> Vec<(usize, usize)> {
    let (prev, want) = (state_at(w, sinks, u), state_at(w, sinks, u + 1));
    let (members, at): (Vec<usize>, u64) = match wrong.iter().find(|&&i| owner[i] == usize::MAX) {
        Some(_) => (
            wrong
                .iter()
                .copied()
                .filter(|&i| owner[i] == usize::MAX)
                .collect(),
            w.red(u) as u64,
        ),
        None => {
            let s = &sinks[owner[wrong[0]]];
            let at = s.table.get(&s.pair(u)).map_or(u, |&(_, at)| at);
            (
                wrong
                    .iter()
                    .copied()
                    .filter(|&i| owner[i] == owner[wrong[0]])
                    .collect(),
                at,
            )
        }
    };
    let sa = state_at(w, sinks, at);
    let next: Vec<u8> = members.iter().map(|&i| want.get(w.locs[i])).collect();
    missed(e, &w.locs, &members, &sa, &prev, &next, stats)
}

/// [`crate::orbit::orbit`] of calls of `pc` with `A = acc`, its state the memory in `keep`, found
/// with the groups nothing else reads masked out (`docs/memo.md`); `bus` must be plain
/// memory. Where the result cannot be checked it is [`super::memo_orbit`]'s at [`Grain::Split`]
/// and leaves what that leaves; otherwise `cpu` and `bus` are left as they were.
#[allow(clippy::too_many_arguments)]
pub fn mask_orbit<B: Bus>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    limit: usize,
    volatile: &AddrSet,
    keep: &AddrSet,
    mut stopped: impl FnMut() -> bool,
) -> (Orbit, MaskStats) {
    let mut ram = Box::new([0u8; 0x10000]);
    for (a, b) in ram.iter_mut().enumerate() {
        *b = bus.peek(a as u16);
    }
    let start = Mach {
        ram,
        cpu: cpu.clone(),
    };
    let e = Entry {
        pc,
        acc,
        max_cycles,
        volatile,
        keep,
        limit,
        t0: std::time::Instant::now(),
    };
    let mut stats = MaskStats::default();
    let fell = match solve(&e, &start, &mut stopped, &mut stats) {
        Ok(o) => return (o, stats),
        Err(f) => f,
    };
    stats.fell = Some(fell);
    if fell == MaskFall::Stopped {
        let o = Orbit {
            end: End::Stopped,
            states: 0,
            accesses: Vec::new(),
            edges: Vec::new(),
        };
        return (o, stats);
    }
    let (o, m) = memo_orbit(
        cpu,
        bus,
        pc,
        acc,
        max_cycles,
        limit,
        None,
        volatile,
        keep,
        &[],
        Grain::Split,
        stopped,
    );
    stats.memo = Some(m);
    (o, stats)
}

#[cfg(test)]
mod tests {
    use super::super::splitmix;
    use super::super::tests::{brute_over, image, tracked, MAX_CYCLES, PLAY};
    use super::*;

    /// 6502 code at [`PLAY`] with forward branches to labels.
    #[derive(Default)]
    struct Asm {
        code: Vec<u8>,
        labels: Vec<Option<usize>>,
        fixups: Vec<(usize, usize)>,
    }

    impl Asm {
        fn op(&mut self, bytes: &[u8]) -> &mut Self {
            self.code.extend_from_slice(bytes);
            self
        }

        fn label(&mut self) -> usize {
            self.labels.push(None);
            self.labels.len() - 1
        }

        fn here(&mut self, l: usize) -> &mut Self {
            self.labels[l] = Some(self.code.len());
            self
        }

        /// A branch of opcode `op` to label `l`.
        fn branch(&mut self, op: u8, l: usize) -> &mut Self {
            self.code.extend([op, 0]);
            self.fixups.push((self.code.len() - 1, l));
            self
        }

        fn done(&mut self) -> Vec<u8> {
            for &(at, l) in &self.fixups {
                let to = self.labels[l].expect("label placed") as i64;
                self.code[at] = (to - at as i64 - 1) as i8 as u8;
            }
            self.code.clone()
        }
    }

    const BNE: u8 = 0xD0;
    const BEQ: u8 = 0xF0;

    /// `cell` counts 0 to `period - 1` and back to 0; branches to `wrap` when it went back.
    fn count(a: &mut Asm, cell: u8, period: u8, wrap: Option<usize>) {
        let skip = a.label();
        a.op(&[0xE6, cell, 0xA5, cell, 0xC9, period])
            .branch(BNE, skip)
            .op(&[0xA9, 0x00, 0x85, cell]);
        if let Some(w) = wrap {
            a.op(&[0xA9, 0x00]).branch(BEQ, w);
        }
        a.here(skip);
    }

    /// Where `cell` holds `v`, also store to `out`: an access some states make.
    fn event(a: &mut Asm, cell: u8, v: u8, out: u8) {
        let skip = a.label();
        a.op(&[0xA5, cell, 0xC9, v])
            .branch(BNE, skip)
            .op(&[0x85, out])
            .here(skip);
    }

    fn keep() -> AddrSet {
        tracked().into_iter().map(|a| a as u16).collect()
    }

    /// [`mask_orbit`] of `m` with its sets asserted equal to the brute-force orbit's, and its
    /// whole repeat to that orbit's where it gives one.
    fn agree(m: &[u8; 0x10000], limit: usize) -> MaskStats {
        let want = brute_over(m, limit, MAX_CYCLES, &[]).0;
        let (mut ram, mut cpu) = (Box::new(*m), Cpu::new());
        let none = AddrSet::default();
        let (got, stats) = mask_orbit(
            &mut cpu,
            &mut *ram,
            PLAY,
            0,
            MAX_CYCLES,
            limit,
            &none,
            &keep(),
            || false,
        );
        let apart = |a: &[u64], b: &[u64]| -> Vec<String> {
            a.iter()
                .filter(|k| b.binary_search(k).is_err())
                .map(|k| format!("{k:x}"))
                .collect()
        };
        assert!(
            got.accesses == want.accesses && got.edges == want.edges,
            "code {:02x?}: accesses missing {:?} extra {:?}, edges missing {:?} extra {:?}: {stats:?}",
            &m[PLAY as usize..PLAY as usize + 0x60],
            apart(&want.accesses, &got.accesses),
            apart(&got.accesses, &want.accesses),
            apart(&want.edges, &got.edges),
            apart(&got.edges, &want.edges),
        );
        if stats.fell.is_none() {
            assert_eq!(got.end, End::Closed);
            if let Some(whole) = stats.whole {
                assert_eq!(whole as usize, want.states);
            }
        } else {
            assert_eq!(got, want);
        }
        stats
    }

    /// A song counter of period `song` and a sweep of period `sweep` it clocks when it wraps,
    /// with an access only at one sweep value: the whole state repeats after `song * sweep`.
    fn clocked(song: u8, sweep: u8) -> Box<[u8; 0x10000]> {
        let mut a = Asm::default();
        let (tick, out) = (a.label(), a.label());
        count(&mut a, 0x10, song, Some(tick));
        a.op(&[0xA9, 0x00]).branch(BEQ, out).here(tick);
        count(&mut a, 0x11, sweep, None);
        a.here(out);
        event(&mut a, 0x11, sweep - 1, 0x20);
        a.op(&[0x60]);
        image(&a.done(), &[])
    }

    #[test]
    fn a_sweep_clocked_by_a_song_loop_is_followed_through_the_joint_period() {
        let stats = agree(&clocked(61, 47), 1 << 20);
        assert_eq!(stats.fell, None);
        let sweep = stats
            .groups
            .iter()
            .find(|g| g.cells == [0x11])
            .expect("group");
        assert!(sweep.sink && sweep.period == 61 * 47, "{sweep:?}");
    }

    #[test]
    fn counters_nothing_reads_are_followed_for_what_they_change() {
        let mut a = Asm::default();
        count(&mut a, 0x10, 4, None);
        count(&mut a, 0x11, 5, None);
        event(&mut a, 0x10, 1, 0x20);
        event(&mut a, 0x11, 2, 0x21);
        a.op(&[0x60]);
        let stats = agree(&image(&a.done(), &[]), 1000);
        assert_eq!(stats.fell, None);
    }

    #[test]
    fn a_cell_read_only_where_two_counters_meet_is_still_covered() {
        let mut a = Asm::default();
        let (tick, out, skip) = (a.label(), a.label(), a.label());
        count(&mut a, 0x10, 13, Some(tick));
        a.op(&[0xA9, 0x00]).branch(BEQ, out).here(tick);
        count(&mut a, 0x11, 11, None);
        a.here(out);
        a.op(&[0xA5, 0x11, 0x85, 0x12, 0xA5, 0x10, 0xC9, 0x07])
            .branch(BNE, skip)
            .op(&[0xA5, 0x11, 0xC9, 0x09])
            .branch(BNE, skip)
            .op(&[0xA5, 0x12, 0x85, 0x21])
            .here(skip)
            .op(&[0x60]);
        agree(&image(&a.done(), &[]), 1 << 20);
    }

    #[test]
    fn a_volatile_load_falls_back_to_the_memo() {
        let code = [0xAD, 0x00, 0xD0, 0xE6, 0x10, 0x60];
        let m = image(&code, &[]);
        let mut volatile = AddrSet::default();
        volatile.insert(0xD000);
        let (mut ram, mut cpu) = (Box::new(*m), Cpu::new());
        let (got, stats) = mask_orbit(
            &mut cpu,
            &mut *ram,
            PLAY,
            0,
            MAX_CYCLES,
            100,
            &volatile,
            &keep(),
            || false,
        );
        assert_eq!(stats.fell, Some(MaskFall::Unsupported));
        assert_eq!(got.end, End::Volatile);
        assert!(stats.memo.is_some());
    }

    #[test]
    fn a_limit_below_the_repeat_falls_back_to_the_memo() {
        let stats = agree(&clocked(7, 5), 20);
        assert_eq!(stats.fell, Some(MaskFall::Long));
    }

    #[test]
    fn the_stop_probe_ends_the_orbit_stopped() {
        let m = clocked(7, 5);
        let (mut ram, mut cpu) = (Box::new(*m), Cpu::new());
        let (got, stats) = mask_orbit(
            &mut cpu,
            &mut *ram,
            PLAY,
            0,
            MAX_CYCLES,
            100,
            &AddrSet::default(),
            &keep(),
            || true,
        );
        assert_eq!(
            (got.end, stats.fell),
            (End::Stopped, Some(MaskFall::Stopped))
        );
        assert!(ram[..] == m[..], "left as it was");
    }

    #[test]
    fn random_odometers_and_their_events_agree_with_the_orbit() {
        let mut seed = 11;
        for _ in 0..48 {
            let mut a = Asm::default();
            let n = 2 + splitmix(&mut seed) as usize % 3;
            for i in 0..n as u8 {
                let p = 2 + (splitmix(&mut seed) % 23) as u8;
                let (cell, flag, skip) = (0x10 + i, 0x30 + i, a.label());
                if i > 0 && splitmix(&mut seed).is_multiple_of(2) {
                    a.op(&[0xA5, flag - 1]).branch(BEQ, skip);
                }
                let (wrap, out) = (a.label(), a.label());
                count(&mut a, cell, p, Some(wrap));
                a.op(&[0xA9, 0x00, 0x85, flag])
                    .branch(BEQ, out)
                    .here(wrap)
                    .op(&[0xA9, 0x01, 0x85, flag])
                    .here(out)
                    .here(skip);
                if splitmix(&mut seed).is_multiple_of(2) {
                    event(
                        &mut a,
                        cell,
                        (splitmix(&mut seed) % p as u64) as u8,
                        0x20 + i,
                    );
                }
            }
            a.op(&[0x60]);
            agree(&image(&a.done(), &[]), 1 << 20);
        }
    }

    /// [`mask_orbit`] of `m` on a pool of `threads` threads.
    fn on_threads(m: &[u8; 0x10000], threads: usize) -> (Orbit, MaskStats) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| {
            let (mut ram, mut cpu) = (Box::new(*m), Cpu::new());
            mask_orbit(
                &mut cpu,
                &mut *ram,
                PLAY,
                0,
                MAX_CYCLES,
                1 << 20,
                &AddrSet::default(),
                &keep(),
                || false,
            )
        })
    }

    #[test]
    fn the_result_and_its_counts_do_not_depend_on_the_threads() {
        for m in [clocked(61, 47), clocked(7, 5)] {
            let one = on_threads(&m, 1);
            for threads in [2, 5] {
                assert_eq!(on_threads(&m, threads), one);
            }
        }
    }

    #[test]
    fn a_cell_every_call_writes_before_reading_is_not_perturbed() {
        let mut a = Asm::default();
        count(&mut a, 0x10, 9, None);
        a.op(&[0xA5, 0x10, 0x85, 0x12, 0xA5, 0x12, 0x85, 0x13]);
        event(&mut a, 0x13, 4, 0x20);
        a.op(&[0x60]);
        let m = image(&a.done(), &[]);
        let start = Mach {
            ram: Box::new(*m),
            cpu: Cpu::new(),
        };
        let (none, kept) = (AddrSet::default(), keep());
        let e = Entry {
            pc: PLAY,
            acc: 0,
            max_cycles: MAX_CYCLES,
            volatile: &none,
            keep: &kept,
            limit: 1 << 20,
            t0: std::time::Instant::now(),
        };
        let p = probe(&e, &start, &[], &mut || false).expect("probe");
        let read = read(&p.locs, &[&p.rec]);
        let at = |a: u32| read[p.locs.iter().position(|&l| l == a).expect("a cell")];
        assert!(at(0x10) && !at(0x12) && !at(0x13));
        agree(&m, 1 << 20);
    }
}
