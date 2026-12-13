//! Replays of an entry's calls for `jennings.coverage.facts`: the bytes of chosen cells as
//! each executed instruction fetches them ([`fetch_calls`]), each data access placed in its
//! instruction ([`slot_calls`]), both with a census in one pass ([`value_calls`]), and the
//! values chosen bytes hold as the calls write them ([`stored_calls`]).

use std::collections::BTreeSet;
use std::mem::take;

use crate::access::Accesses;
use crate::bus::Bus;
use crate::census::Census;
use crate::cpu::Cpu;
use crate::run::{run_to_rts, AddrSet, Stop};
use crate::taint::FxSet;

/// Per-opcode facts the fetch replay takes: instruction length, and whether its operand
/// bytes form an address or a control transfer.
pub struct Opcodes {
    pub length: [u8; 256],
    pub addressing: [bool; 256],
}

/// The fetches of cells over calls: `held` each byte as the calls' writes of cells left it
/// (other bytes as they started), and per fetch of a cell its address, the value it held
/// then and whether it formed an address or transfer, call by call, each call's opcode
/// fetches first, then its first and its second operand bytes.
pub struct Fetches {
    pub held: Vec<u8>,
    pub addr: Vec<u16>,
    pub value: Vec<u8>,
    pub operand: Vec<bool>,
    mask: AddrSet,
    ops: Opcodes,
    part: [Vec<(u16, u8, bool)>; 3],
    early: Vec<(u16, u8)>,
    started: bool,
    step: u64,
}

impl Fetches {
    /// Fetches of the cells `mask` from the 64 KiB `held`.
    pub fn new(held: Vec<u8>, mask: AddrSet, ops: Opcodes) -> Self {
        assert_eq!(held.len(), 0x10000, "held is 64 KiB");
        Fetches {
            held,
            addr: Vec::new(),
            value: Vec::new(),
            operand: Vec::new(),
            mask,
            ops,
            part: [Vec::new(), Vec::new(), Vec::new()],
            early: Vec::new(),
            started: false,
            step: 0,
        }
    }

    /// The byte at `a` as the current instruction fetches it: the call's first instruction
    /// sees none of the writes made before it, its return address among them.
    #[inline(always)]
    fn view(&self, a: u16) -> u8 {
        if self.step == 0 {
            if let Some(&(_, v)) = self.early.iter().find(|(e, _)| *e == a) {
                return v;
            }
        }
        self.held[a as usize]
    }

    #[inline(always)]
    fn wrote(&mut self, a: u16, v: u8) {
        if self.mask.contains(a) {
            if !self.started && !self.early.iter().any(|(e, _)| *e == a) {
                self.early.push((a, self.held[a as usize]));
            }
            self.held[a as usize] = v;
        }
    }

    #[inline(always)]
    fn instruction(&mut self, pc: u16) {
        let op = self.view(pc);
        for j in 0..3u16 {
            let a = pc.wrapping_add(j);
            if !self.mask.contains(a) || (j > 0 && self.ops.length[op as usize] as u16 <= j) {
                continue;
            }
            let kind = j > 0 && self.ops.addressing[op as usize];
            self.part[j as usize].push((a, self.view(a), kind));
        }
    }

    fn begin(&mut self) {
        self.early.clear();
        self.started = false;
        self.step = 0;
    }

    fn end(&mut self) {
        for p in self.part.iter_mut() {
            for (a, v, k) in p.drain(..) {
                self.addr.push(a);
                self.value.push(v);
                self.operand.push(k);
            }
        }
    }

    /// As [`Fetches::end`], the call's fetches kept in `seen` instead.
    fn fold(&mut self, seen: &mut Seen) {
        for p in self.part.iter_mut() {
            for (a, v, k) in p.drain(..) {
                seen.add(a, v, k);
            }
        }
    }
}

/// What [`Valued`] keeps of the fetches of each cell: the values it held when fetched,
/// whether it was fetched, and whether some fetch formed no address or transfer.
pub struct Seen {
    index: Vec<u32>,
    pub cells: Vec<u16>,
    pub values: Vec<[u64; 4]>,
    pub fetched: Vec<bool>,
    pub other: Vec<bool>,
}

impl Seen {
    /// Nothing seen yet of the cells `mask`.
    pub fn new(mask: &AddrSet) -> Self {
        let cells: Vec<u16> = (0..=0xFFFFu16).filter(|&a| mask.contains(a)).collect();
        let mut index = vec![u32::MAX; 0x10000];
        for (i, &a) in cells.iter().enumerate() {
            index[a as usize] = i as u32;
        }
        let n = cells.len();
        Seen {
            index,
            cells,
            values: vec![[0; 4]; n],
            fetched: vec![false; n],
            other: vec![false; n],
        }
    }

    #[inline(always)]
    fn add(&mut self, a: u16, v: u8, operand: bool) {
        let i = self.index[a as usize] as usize;
        self.values[i][v as usize >> 6] |= 1 << (v & 63);
        self.fetched[i] = true;
        self.other[i] |= !operand;
    }
}

/// `inner` with [`Fetches`] noting each instruction's start and each write of a cell.
struct Fetching<'a, B: Bus> {
    inner: &'a mut B,
    f: &'a mut Fetches,
    last: Option<u64>,
}

impl<B: Bus> Bus for Fetching<'_, B> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.inner.read(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.f.wrote(addr, v);
        self.inner.write(addr, v)
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.inner.load(addr)
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.f.wrote(addr, v);
        self.inner.store(addr, v)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.inner.stack_read(addr)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.f.wrote(addr, v);
        self.inner.stack_write(addr, v)
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        if self.last != Some(cpu.steps) {
            self.last = Some(cpu.steps);
            self.f.instruction(cpu.pc);
            self.f.started = true;
            self.f.step += 1;
        }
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

/// `calls` calls of `pc` with `A = acc` (each as [`run_to_rts`], whatever ends it), their
/// fetches added to `f`; how the last ended.
#[allow(clippy::too_many_arguments)]
pub fn fetch_calls<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    calls: usize,
    f: &mut Fetches,
    mut stopped: S,
) -> Stop {
    let mut stop = Stop::Sp;
    for _ in 0..calls {
        f.begin();
        let mut b = Fetching {
            inner: bus,
            f,
            last: None,
        };
        stop = run_to_rts(cpu, &mut b, pc, acc, None, max_cycles, None, &mut stopped);
        f.end();
        if stop == Stop::Stopped {
            break;
        }
    }
    stop
}

/// Per-opcode facts the slot replay takes: the data accesses the core logs per execution,
/// whether its mode indexes or points, its index mask, and whether it is `(zp,X)`.
pub struct Slots {
    pub accesses: [u8; 256],
    pub indexes: [bool; 256],
    pub wrap: [u16; 256],
    pub points_x: [bool; 256],
}

/// What [`slot_calls`] gathers: slot keys `pc << 36 | store << 35 | i << 32 | addr`, pair
/// keys with the address replaced by `base << 16 | index`, and the PCs no fixed count splits;
/// with `pairs_only`, no slot keys.
#[derive(Default)]
pub struct Placed {
    pub keys: FxSet<u64>,
    pub pairs: FxSet<u64>,
    pub open: BTreeSet<u16>,
    pub pairs_only: bool,
}

impl Placed {
    /// Add one call's data accesses `log` (`pc << 17 | write << 16 | addr`) with their
    /// `bases`, each opcode read from `code`.
    pub fn add(&mut self, log: &[u64], bases: &[u16], code: &[u8], t: &Slots) {
        let mut s = 0;
        while s < log.len() {
            let pc = (log[s] >> 17) as u16;
            let mut e = s + 1;
            while e < log.len() && (log[e] >> 17) as u16 == pc {
                e += 1;
            }
            let op = code[pc as usize] as usize;
            let n = t.accesses[op] as usize;
            if n == 0 || (e - s) % n != 0 {
                self.open.insert(pc);
                s = e;
                continue;
            }
            if self.pairs_only && !t.indexes[op] {
                s = e;
                continue;
            }
            for k in s..e {
                let i = (k - s) % n;
                let addr = log[k] & 0xFFFF;
                let key = (pc as u64) << 36 | (log[k] >> 16 & 1) << 35 | (i as u64) << 32;
                if !self.pairs_only {
                    self.keys.insert(key | addr);
                }
                if t.indexes[op] && i >= if n >= 3 { 2 } else { 0 } {
                    let (base, index) = if t.points_x[op] {
                        (log[k - i] & 0xFFFF, addr)
                    } else {
                        let b = bases[k] as u64;
                        (
                            b,
                            (addr as u16).wrapping_sub(b as u16) as u64 & t.wrap[op] as u64,
                        )
                    };
                    self.pairs.insert(key | base << 16 | index);
                }
            }
            s = e;
        }
    }
}

/// `calls` calls of `pc` with `A = acc` (each as [`run_to_rts`], whatever ends it), each
/// call's data accesses placed into `placed` (opcodes read from `code`); how the last ended.
#[allow(clippy::too_many_arguments)]
pub fn slot_calls<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    calls: usize,
    code: &[u8],
    t: &Slots,
    placed: &mut Placed,
    mut stopped: S,
) -> Stop {
    let mut stop = Stop::Sp;
    for _ in 0..calls {
        let mut b = Accesses::with_bases(bus, None);
        stop = run_to_rts(cpu, &mut b, pc, acc, None, max_cycles, None, &mut stopped);
        placed.add(&b.log, &b.bases, code, t);
        if stop == Stop::Stopped {
            break;
        }
    }
    stop
}

/// The observers of one pass over calls ([`value_calls`]): the fetches of cells kept per cell
/// ([`Seen`]), each call's data accesses placed for their pairs ([`Placed`], pairs only) and,
/// where given, the values bytes hold ([`Stored`]).
pub struct Valued {
    pub fetches: Fetches,
    pub seen: Seen,
    pub placed: Placed,
    pub stored: Option<Stored>,
    pub calls: usize,
    pairs: bool,
    code: Vec<u8>,
    slots: Slots,
    log: Vec<u64>,
    bases: Vec<u16>,
}

impl Valued {
    /// The fetches of the cells `mask` from the 64 KiB `held`, and with `pairs` the pairs
    /// placed by `slots` with opcodes read from the 64 KiB `code`.
    pub fn new(
        held: Vec<u8>,
        mask: AddrSet,
        ops: Opcodes,
        code: Vec<u8>,
        slots: Slots,
        pairs: bool,
    ) -> Self {
        assert_eq!(code.len(), 0x10000, "code is 64 KiB");
        Valued {
            seen: Seen::new(&mask),
            fetches: Fetches::new(held, mask, ops),
            placed: Placed {
                pairs_only: true,
                ..Placed::default()
            },
            stored: None,
            calls: 0,
            pairs,
            code,
            slots,
            log: Vec::new(),
            bases: Vec::new(),
        }
    }
}

/// `calls` calls of `pc` with `A = acc`, each seen at once by `v`'s observers and, where
/// given, added to `census` ([`Census::run`]); how the last ended. With a census a call that
/// does not return ends the pass, as it ends the census; without, each call runs whatever
/// ended the one before, as [`fetch_calls`] and [`slot_calls`] run them.
#[allow(clippy::too_many_arguments)]
pub fn value_calls<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    calls: usize,
    v: &mut Valued,
    mut census: Option<&mut Census>,
    mut stopped: S,
) -> Stop {
    let mut stop = Stop::Sp;
    let mut stored = v.stored.take();
    for _ in 0..calls {
        stop = match stored.as_mut() {
            Some(s) => {
                let mut b = Storing { inner: bus, s };
                let stop = valued_call(
                    cpu,
                    &mut b,
                    pc,
                    acc,
                    max_cycles,
                    v,
                    census.as_deref_mut(),
                    &mut stopped,
                );
                s.calls += 1;
                stop
            }
            None => valued_call(
                cpu,
                bus,
                pc,
                acc,
                max_cycles,
                v,
                census.as_deref_mut(),
                &mut stopped,
            ),
        };
        if stop == Stop::Stopped || (census.is_some() && stop != Stop::Sp) {
            break;
        }
    }
    v.stored = stored;
    stop
}

/// One call of [`value_calls`] on `bus`.
#[allow(clippy::too_many_arguments)]
fn valued_call<B: Bus>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    v: &mut Valued,
    census: Option<&mut Census>,
    stopped: &mut impl FnMut() -> bool,
) -> Stop {
    v.fetches.begin();
    let mut f = Fetching {
        inner: bus,
        f: &mut v.fetches,
        last: None,
    };
    let stop = if v.pairs {
        let mut a = Accesses::with_bases(&mut f, None);
        a.log = take(&mut v.log);
        a.bases = take(&mut v.bases);
        let stop = one(cpu, &mut a, pc, acc, max_cycles, census, stopped);
        let (mut log, mut bases) = (take(&mut a.log), take(&mut a.bases));
        v.placed.add(&log, &bases, &v.code, &v.slots);
        log.clear();
        bases.clear();
        (v.log, v.bases) = (log, bases);
        stop
    } else {
        one(cpu, &mut f, pc, acc, max_cycles, census, stopped)
    };
    v.fetches.fold(&mut v.seen);
    v.calls += 1;
    stop
}

/// The values chosen bytes hold over calls: per byte, a set of byte values of the one it started
/// with and every value a write of the calls stored to it.
pub struct Stored {
    index: Vec<u32>,
    pub cells: Vec<u16>,
    pub values: Vec<[u64; 4]>,
    pub calls: usize,
}

impl Stored {
    /// The bytes of `mask`, each holding its value in `start`, one byte per address.
    pub fn new(mask: &AddrSet, start: &[u8]) -> Self {
        assert_eq!(start.len(), 0x10000, "start is 64 KiB");
        let cells: Vec<u16> = (0..=0xFFFFu16).filter(|&a| mask.contains(a)).collect();
        let mut index = vec![u32::MAX; 0x10000];
        for (i, &a) in cells.iter().enumerate() {
            index[a as usize] = i as u32;
        }
        let mut s = Stored {
            index,
            values: vec![[0; 4]; cells.len()],
            cells,
            calls: 0,
        };
        for a in s.cells.clone() {
            s.wrote(a, start[a as usize]);
        }
        s
    }

    #[inline(always)]
    fn wrote(&mut self, a: u16, v: u8) {
        let i = self.index[a as usize];
        if i != u32::MAX {
            self.values[i as usize][v as usize >> 6] |= 1 << (v & 63);
        }
    }

    /// The values the byte `a` of the mask has held, ascending; None for a byte outside it.
    pub fn held(&self, a: u16) -> Option<Vec<u8>> {
        let i = self.index[a as usize];
        (i != u32::MAX).then(|| {
            let w = &self.values[i as usize];
            (0..=255u8)
                .filter(|&v| w[v as usize >> 6] >> (v & 63) & 1 != 0)
                .collect()
        })
    }
}

/// `inner` with [`Stored`] noting every write: a data store, a read-modify-write's store, a
/// push and the return address a call pushes.
struct Storing<'a, B: Bus> {
    inner: &'a mut B,
    s: &'a mut Stored,
}

impl<B: Bus> Bus for Storing<'_, B> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.inner.read(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.s.wrote(addr, v);
        self.inner.write(addr, v)
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.inner.load(addr)
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.s.wrote(addr, v);
        self.inner.store(addr, v)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.inner.stack_read(addr)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.s.wrote(addr, v);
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

/// `calls` calls of `pc` with `A = acc`, every value their writes store to a byte of `s`
/// added to it, and where given each call added to `census` ([`Census::run`]); how the last
/// ended. With a census a call that does not return ends the run, as it ends the census;
/// without, each call runs whatever ended the one before, as [`fetch_calls`] runs them.
#[allow(clippy::too_many_arguments)]
pub fn stored_calls<B: Bus, S: FnMut() -> bool>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    calls: usize,
    s: &mut Stored,
    mut census: Option<&mut Census>,
    mut stopped: S,
) -> Stop {
    let mut stop = Stop::Sp;
    for _ in 0..calls {
        let mut b = Storing { inner: bus, s };
        stop = one(
            cpu,
            &mut b,
            pc,
            acc,
            max_cycles,
            census.as_deref_mut(),
            &mut stopped,
        );
        s.calls += 1;
        if stop == Stop::Stopped || (census.is_some() && stop != Stop::Sp) {
            break;
        }
    }
    stop
}

/// One call of `pc` with `A = acc` on `bus`, added to `census` where given.
fn one<B: Bus>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    census: Option<&mut Census>,
    stopped: &mut impl FnMut() -> bool,
) -> Stop {
    match census {
        Some(c) => c.run(
            cpu,
            bus,
            pc,
            acc,
            max_cycles,
            1,
            None,
            |b, x| b.peek(x),
            stopped,
        ),
        None => run_to_rts(cpu, bus, pc, acc, None, max_cycles, None, stopped),
    }
}

#[cfg(test)]
mod tests {
    use super::{stored_calls, Placed, Slots, Stored};
    use crate::census::Census;
    use crate::cpu::Cpu;
    use crate::run::{AddrSet, Stop};

    /// INC $20 ; LDX #1 ; LDA #7 ; STA $30,X ; ASL $31 ; STA $1100 ; RTS, from $1000.
    fn writer() -> Box<[u8; 0x10000]> {
        let mut m = Box::new([0u8; 0x10000]);
        let code = [
            0xE6, 0x20, 0xA2, 0x01, 0xA9, 0x07, 0x95, 0x30, 0x06, 0x31, 0x8D, 0x00, 0x11, 0x60,
        ];
        m[0x1000..0x1000 + code.len()].copy_from_slice(&code);
        m[0x20] = 5;
        m
    }

    #[test]
    fn stored_holds_the_start_value_and_every_value_written() {
        let mask: AddrSet = [0x20, 0x31, 0x40, 0x1FE].into_iter().collect();
        let m = writer();
        let mut s = Stored::new(&mask, &m[..]);
        let (mut cpu, mut bus) = (Cpu::new(), m.clone());
        let stop = stored_calls(
            &mut cpu,
            &mut *bus,
            0x1000,
            0,
            1000,
            3,
            &mut s,
            None,
            || false,
        );
        assert_eq!((stop, s.calls), (Stop::Sp, 3));
        assert_eq!(s.cells, [0x20, 0x31, 0x40, 0x1FE]);
        assert_eq!(s.held(0x20).unwrap(), [5, 6, 7, 8]);
        assert_eq!(s.held(0x31).unwrap(), [0, 7, 14]);
        assert_eq!(s.held(0x40).unwrap(), [0]);
        assert_eq!(s.held(0x1FE).unwrap(), [0, 1]);
        assert_eq!(s.held(0x1100), None);
        assert_eq!(bus[0x1100], 7);
    }

    #[test]
    fn a_census_runs_along_and_ends_at_a_call_that_does_not_return() {
        let mask: AddrSet = [0x20].into_iter().collect();
        let m = writer();
        let mut s = Stored::new(&mask, &m[..]);
        let mut census = Census::new(vec![]);
        let (mut cpu, mut bus) = (Cpu::new(), m.clone());
        let c = Some(&mut census);
        let stop = stored_calls(&mut cpu, &mut *bus, 0x1000, 0, 1000, 4, &mut s, c, || false);
        assert_eq!((stop, census.calls(), s.calls), (Stop::Sp, 4, 4));
        assert_eq!(s.held(0x20).unwrap(), [5, 6, 7, 8, 9]);
        bus[0x100D] = 0x02;
        let c = Some(&mut census);
        let stop = stored_calls(&mut cpu, &mut *bus, 0x1000, 0, 1000, 3, &mut s, c, || false);
        assert_eq!((stop, s.calls), (Stop::Cycles, 5));
        assert_eq!(s.held(0x20).unwrap(), [5, 6, 7, 8, 9, 10]);
    }

    fn tables() -> Slots {
        let mut t = Slots {
            accesses: [0; 256],
            indexes: [false; 256],
            wrap: [0xFFFF; 256],
            points_x: [false; 256],
        };
        t.accesses[0xAD] = 1;
        (t.accesses[0xB1], t.indexes[0xB1]) = (3, true);
        t
    }

    #[test]
    fn runs_no_count_splits_are_open() {
        let mut code = vec![0u8; 0x10000];
        code[0x1000] = 0xAD;
        let log = [0x1000u64 << 17 | 0x20, 0x1000 << 17 | 0x21];
        let mut p = Placed::default();
        p.add(&log[..1], &[0x20], &code, &tables());
        assert_eq!(p.keys.len(), 1);
        assert!(p.pairs.is_empty() && p.open.is_empty());
        code[0x1000] = 0xB1;
        let mut p = Placed::default();
        p.add(&log, &[0x20, 0x21], &code, &tables());
        assert!(p.keys.is_empty() && p.open.contains(&0x1000));
    }

    #[test]
    fn pairs_only_gathers_no_slot_keys() {
        let mut code = vec![0u8; 0x10000];
        code[0x1000] = 0xB1;
        let log = [
            0x1000u64 << 17 | 0x10,
            0x1000 << 17 | 0x11,
            0x1000 << 17 | 0x2005,
        ];
        let mut p = Placed {
            pairs_only: true,
            ..Placed::default()
        };
        p.add(&log, &[0x10, 0x11, 0x2000], &code, &tables());
        assert!(p.keys.is_empty() && p.pairs.len() == 1 && p.open.is_empty());
    }

    #[test]
    fn a_pointer_access_pairs_its_base_and_index() {
        let mut code = vec![0u8; 0x10000];
        code[0x1000] = 0xB1;
        let log = [
            0x1000u64 << 17 | 0x10,
            0x1000 << 17 | 0x11,
            0x1000 << 17 | 0x2005,
        ];
        let mut p = Placed::default();
        p.add(&log, &[0x10, 0x11, 0x2000], &code, &tables());
        assert_eq!(p.keys.len(), 3);
        let key = 0x1000u64 << 36 | 2 << 32;
        assert_eq!(
            p.pairs.iter().copied().collect::<Vec<_>>(),
            [key | 0x2000 << 16 | 5]
        );
    }
}
