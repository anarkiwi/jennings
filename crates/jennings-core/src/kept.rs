//! Units of sink groups followed through the kept cells' cycle (`docs/memo.md`): each unit's
//! transitions tabled from the stepped calls, and a situation the table lacks run as the
//! call at its phase of the cycle with the unit's cells set.

use std::hash::Hasher;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::access::Accesses;
use crate::bus::Bus;
use crate::cpu::Cpu;
use crate::memo::{memo_calls, Calls, Grain};
use crate::run::{run_to_rts, AddrSet, Stop, Trace};
use crate::taint::{Fx, FxMap, FxSet, REG};

/// The stepped calls: `rows` (`width` bytes each) of the cells at each call's entry, the kept
/// cells being the first `kept` columns and repeating first at `tail + period`.
pub struct Cycle<'a> {
    pub rows: &'a [u8],
    pub width: usize,
    pub kept: usize,
    pub tail: usize,
    pub period: usize,
}

impl Cycle<'_> {
    fn row(&self, t: usize) -> &[u8] {
        &self.rows[t * self.width..(t + 1) * self.width]
    }

    fn len(&self) -> usize {
        self.rows.len() / self.width
    }

    /// The stepped call whose kept cells are those of call `t`.
    fn phase(&self, t: usize) -> usize {
        match t < self.tail + self.period {
            true => t,
            false => self.tail + (t - self.tail) % self.period,
        }
    }
}

/// The routine: the state the calls start from and how a call is made.
pub struct Routine<'a> {
    pub ram: &'a [u8; 0x10000],
    pub cpu: &'a Cpu,
    pub cells: &'a [u32],
    pub pc: u16,
    pub acc: u8,
    pub max_cycles: u64,
    pub volatile: &'a AddrSet,
}

/// A unit: the columns of its cells and of its context.
pub struct Unit {
    pub own: Vec<usize>,
    pub context: Vec<usize>,
}

/// What following a unit found: whether it repeated, the situations run and calls stepped,
/// and the accesses (`pc << 17 | write << 16 | addr`) and edges (`pc << 16 | next`) of the
/// situations run.
#[derive(Default)]
pub struct Followed {
    pub repeated: bool,
    pub runs: u64,
    pub steps: u64,
    pub accesses: Events,
    pub edges: Events,
}

/// A set of access or edge keys.
pub type Events = FxSet<u64>;

/// A RAM image recording the addresses written, to be put back after a call.
struct Undo<'a> {
    ram: &'a mut [u8; 0x10000],
    dirty: Vec<u16>,
}

impl Bus for Undo<'_> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.dirty.push(addr);
        self.ram[addr as usize] = v
    }
}

fn put(cpu: &mut Cpu, ram: &mut Undo, loc: u32, v: u8) {
    match loc < REG {
        true => ram.write(loc as u16, v),
        false => set(cpu, loc, v),
    }
}

/// Set register location `loc` ([`REG`] + index) to `v`, a flag to whether `v` is nonzero.
fn set(cpu: &mut Cpu, loc: u32, v: u8) {
    let f = (v != 0) as u8;
    match loc - REG {
        0 => cpu.a = v,
        1 => cpu.x = v,
        2 => cpu.y = v,
        3 => cpu.sp = v,
        8 => cpu.c = f,
        9 => cpu.z = f,
        10 => cpu.i = f,
        11 => cpu.d = f,
        12 => cpu.b = f,
        13 => cpu.v = f,
        14 => cpu.n = f,
        _ => {}
    }
}

fn get(cpu: &Cpu, ram: &[u8], loc: u32) -> u8 {
    if loc < REG {
        return ram[loc as usize];
    }
    match loc - REG {
        0 => cpu.a,
        1 => cpu.x,
        2 => cpu.y,
        3 => cpu.sp,
        8 => cpu.c,
        9 => cpu.z,
        10 => cpu.i,
        11 => cpu.d,
        12 => cpu.b,
        13 => cpu.v,
        14 => cpu.n,
        _ => 0,
    }
}

/// A machine reset to the routine's state before each call.
struct Machine<'a> {
    routine: &'a Routine<'a>,
    ram: Box<[u8; 0x10000]>,
    trace: Trace,
}

/// A situation run: the unit's next own cells, and whether the kept cells after it are those
/// given; None where the call does not return or loads a volatile address.
type Ran = Option<(Vec<u8>, bool)>;

/// How a situation is run: the call from `row` with the `own` columns set to `values`, the
/// kept cells after it compared with `kept`, its events added to `got` where it is run alone.
trait Runner {
    fn run(
        &mut self,
        row: &[u8],
        own: &[usize],
        values: &[u8],
        kept: &[u8],
        got: &mut Followed,
    ) -> Ran;
}

impl Runner for Machine<'_> {
    fn run(
        &mut self,
        row: &[u8],
        own: &[usize],
        values: &[u8],
        kept: &[u8],
        got: &mut Followed,
    ) -> Ran {
        Machine::run(self, row, own, values, kept, got)
    }
}

/// Situations run through one memo over a RAM image recording the addresses written; the
/// memo gathers their events.
struct Memoised<'c, 't, 'r, 'a, 'm, 'u> {
    routine: &'a Routine<'a>,
    calls: &'c mut Calls<'t, 'r, 'm, Undo<'u>>,
}

impl Memoised<'_, '_, '_, '_, '_, '_> {
    fn put(&mut self, cpu: &mut Cpu, loc: u32, v: u8) {
        match loc < REG {
            true => self.poke(loc as u16, v),
            false => set(cpu, loc, v),
        }
    }

    /// Set the byte at `addr` to `v` where it differs.
    fn poke(&mut self, addr: u16, v: u8) {
        if self.calls.peek(addr) != v {
            self.calls.poke(addr, v);
        }
    }

    fn get(&mut self, cpu: &Cpu, loc: u32) -> u8 {
        match loc < REG {
            true => self.calls.peek(loc as u16),
            false => get(cpu, &[], loc),
        }
    }
}

impl Runner for Memoised<'_, '_, '_, '_, '_, '_> {
    fn run(
        &mut self,
        row: &[u8],
        own: &[usize],
        values: &[u8],
        kept: &[u8],
        _got: &mut Followed,
    ) -> Ran {
        let r = self.routine;
        let mut cpu = r.cpu.clone();
        for (&loc, &v) in r.cells.iter().zip(row) {
            self.put(&mut cpu, loc, v);
        }
        for (&c, &v) in own.iter().zip(values) {
            self.put(&mut cpu, r.cells[c], v);
        }
        let stop = self.calls.call(&mut cpu);
        let ok = stop == Stop::Sp && !cpu.jammed && !self.calls.read_volatile();
        let out = ok.then(|| {
            let next = own.iter().map(|&c| self.get(&cpu, r.cells[c])).collect();
            let cells = r.cells[..kept.len()].iter().zip(kept);
            let same = cells.into_iter().all(|(&loc, &v)| self.get(&cpu, loc) == v);
            (next, same)
        });
        let dirty = std::mem::take(&mut self.calls.bus().dirty);
        for &a in &dirty {
            self.poke(a, r.ram[a as usize]);
        }
        let undo = self.calls.bus();
        undo.dirty = dirty;
        undo.dirty.clear();
        out
    }
}

impl<'a> Machine<'a> {
    fn new(routine: &'a Routine<'a>) -> Self {
        Machine {
            routine,
            ram: Box::new(*routine.ram),
            trace: Trace::new(false),
        }
    }

    /// The call from `row` with the `own` columns set to `values`, its events added to `got`.
    fn run(
        &mut self,
        row: &[u8],
        own: &[usize],
        values: &[u8],
        kept: &[u8],
        got: &mut Followed,
    ) -> Ran {
        let r = self.routine;
        let mut cpu = r.cpu.clone();
        let mut undo = Undo {
            ram: &mut self.ram,
            dirty: Vec::new(),
        };
        for (&loc, &v) in r.cells.iter().zip(row) {
            put(&mut cpu, &mut undo, loc, v);
        }
        for (&c, &v) in own.iter().zip(values) {
            put(&mut cpu, &mut undo, r.cells[c], v);
        }
        self.trace.pc.clear();
        self.trace.cycles.clear();
        let mut acc = Accesses::new(&mut undo, None);
        let stop = run_to_rts(
            &mut cpu,
            &mut acc,
            r.pc,
            r.acc,
            None,
            r.max_cycles,
            Some(&mut self.trace),
            || false,
        );
        let log = std::mem::take(&mut acc.log);
        let ok = stop == Stop::Sp
            && !cpu.jammed
            && !log
                .iter()
                .any(|&k| k >> 16 & 1 == 0 && r.volatile.contains(k as u16));
        let out = ok.then(|| {
            got.accesses.extend(log.iter().copied());
            got.edges.extend(
                self.trace
                    .pc
                    .windows(2)
                    .map(|w| (w[0] as u64) << 16 | w[1] as u64),
            );
            let ram: &[u8; 0x10000] = undo.ram;
            let next = own.iter().map(|&c| get(&cpu, ram, r.cells[c])).collect();
            let same = r.cells[..kept.len()]
                .iter()
                .zip(kept)
                .all(|(&loc, &v)| get(&cpu, ram, loc) == v);
            (next, same)
        });
        for a in undo.dirty.drain(..) {
            undo.ram[a as usize] = r.ram[a as usize];
        }
        out
    }
}

fn pick(row: &[u8], cols: &[usize]) -> Vec<u8> {
    cols.iter().map(|&c| row[c]).collect()
}

/// Follow `unit` through `cycle` from the stepped calls until its state at the cycle's start
/// repeats, running at most `chain` calls and, shared with other units, `runs` situations
/// counted in `ran`.
///
/// With `memo` the situations run through one memo, else each is run alone; the result is the
/// same.
pub fn follow(
    routine: &Routine,
    cycle: &Cycle,
    unit: &Unit,
    (chain, runs): (u64, u64),
    ran: &AtomicU64,
    memo: bool,
) -> Followed {
    if !memo {
        return follow_by(cycle, unit, chain, runs, ran, &mut Machine::new(routine));
    }
    let mut ram = Box::new(*routine.ram);
    let mut undo = Undo {
        ram: &mut ram,
        dirty: Vec::new(),
    };
    let r = routine;
    let (mut got, accesses, edges) = memo_calls(
        &mut undo,
        r.pc,
        r.acc,
        r.max_cycles,
        r.volatile,
        Grain::Split,
        |calls| {
            let mut m = Memoised { routine, calls };
            for &loc in routine.cells.iter().filter(|&&loc| loc < REG) {
                m.calls.poke(loc as u16, routine.ram[loc as usize]);
            }
            follow_by(cycle, unit, chain, runs, ran, &mut m)
        },
    );
    got.accesses.extend(accesses);
    got.edges.extend(edges);
    got
}

/// Values by byte strings, bucketed by a mixed hash of the bytes so that keys differing in any
/// byte spread over the buckets.
struct Table<V>(FxMap<u64, Bucket<V>>);

/// The keys of a [`Table`] whose hashes are one, with their values.
type Bucket<V> = Vec<(Box<[u8]>, V)>;

impl<V> Table<V> {
    fn new() -> Self {
        Table(FxMap::default())
    }

    fn hash(key: &[u8]) -> u64 {
        let mut h = Fx(key.len() as u64);
        h.write(key);
        let z = (h.0 ^ h.0 >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }

    fn get(&self, key: &[u8]) -> Option<&V> {
        let bucket = self.0.get(&Self::hash(key))?;
        bucket.iter().find(|(k, _)| **k == *key).map(|(_, v)| v)
    }

    /// The value at `key`, `value()` put there first where there is none.
    fn get_or_insert(&mut self, key: &[u8], value: impl FnOnce() -> V) -> &V {
        let bucket = self.0.entry(Self::hash(key)).or_default();
        let at = match bucket.iter().position(|(k, _)| **k == *key) {
            Some(at) => at,
            None => {
                bucket.push((key.into(), value()));
                bucket.len() - 1
            }
        };
        &bucket[at].1
    }
}

fn follow_by(
    cycle: &Cycle,
    unit: &Unit,
    chain: u64,
    runs: u64,
    ran: &AtomicU64,
    machine: &mut impl Runner,
) -> Followed {
    let mut got = Followed::default();
    let n = cycle.len();
    let (mut ids, mut count) = (Table::new(), 0u32);
    let ctx: Vec<[u8; 4]> = (0..n)
        .map(|t| {
            let id = *ids.get_or_insert(&pick(cycle.row(t), &unit.context), || {
                count += 1;
                count
            });
            id.to_le_bytes()
        })
        .collect();
    let keyed = |key: &mut Vec<u8>, t: usize, own: &[u8]| {
        key.clear();
        key.extend_from_slice(&ctx[t]);
        key.extend_from_slice(own);
    };
    let (mut table, mut key) = (Table::new(), Vec::new());
    for t in 0..n - 1 {
        keyed(&mut key, t, &pick(cycle.row(t), &unit.own));
        table.get_or_insert(&key, || pick(cycle.row(t + 1), &unit.own));
    }
    let end = cycle.tail + cycle.period;
    let mut own = pick(cycle.row(end), &unit.own);
    let mut aligned = Table::new();
    let mut t = end;
    while got.steps < chain {
        let p = cycle.phase(t);
        if p == cycle.tail {
            let mut fresh = false;
            aligned.get_or_insert(&own, || fresh = true);
            if !fresh {
                got.repeated = true;
                return got;
            }
        }
        keyed(&mut key, p, &own);
        match table.get(&key) {
            Some(next) => own.copy_from_slice(next),
            None => {
                if ran.fetch_add(1, Ordering::Relaxed) >= runs {
                    return got;
                }
                got.runs += 1;
                let kept = &cycle.row(cycle.phase(t + 1))[..cycle.kept];
                match machine.run(cycle.row(p), &unit.own, &own, kept, &mut got) {
                    Some((next, true)) => {
                        own.copy_from_slice(&next);
                        table.get_or_insert(&key, || next);
                    }
                    _ => return got,
                }
            }
        }
        got.steps += 1;
        t += 1;
    }
    got
}

/// [`follow`] of each of `units`, on a thread each.
pub fn follow_all(
    routine: &Routine,
    cycle: &Cycle,
    units: &[Unit],
    bounds: (u64, u64),
    memo: bool,
) -> Vec<Followed> {
    let ran = AtomicU64::new(0);
    std::thread::scope(|s| {
        let handles: Vec<_> = units
            .iter()
            .map(|u| s.spawn(|| follow(routine, cycle, u, bounds, &ran, memo)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a unit's thread panicked"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_holds_the_first_value_of_each_key_however_alike_the_keys() {
        let mut t = Table::new();
        let keys: Vec<Vec<u8>> = (0..=255u8)
            .flat_map(|a| [vec![1, 2, 3, 4, a], vec![a, 2, 3, 4, 5], vec![a]])
            .collect();
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(
                *t.get_or_insert(k, || i),
                keys.iter().position(|x| x == k).unwrap()
            );
        }
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(
                *t.get_or_insert(k, || usize::MAX),
                keys.iter().position(|x| x == k).unwrap()
            );
            assert!(t.get(k).is_some_and(|&v| v <= i));
        }
        assert!(t.get(&[9, 9, 9, 9, 9, 9]).is_none() && t.get(&[]).is_none());
    }
}
