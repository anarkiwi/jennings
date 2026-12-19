//! Devices that answer a proof's reads (docs/devices.md): the C ABI a machine hands them
//! over in ([`Device`]), a safe way to export a Rust model through it ([`Model`],
//! [`export`]), the devices of one run with the call schedule ([`Machine`]) and the bus
//! adapter that places each access on its 6510 cycle and adds the cycles RDY stalls
//! ([`DevBus`]).

use std::ffi::c_void;

use crate::bus::Bus;
use crate::cpu::{Cpu, LINE_IRQ, LINE_NMI, LINE_SO};
use crate::run::AddrSet;
use crate::system::{JnWires, Wire};
use crate::timing_gen::TIMING;

/// The ABI version [`export`] gives a [`Device`]: [`Ops::lines`] is read only from a device of
/// this version.
pub const ABI: u32 = 3;
/// The oldest ABI version a [`Device`] may carry: one without [`Ops::lines`].
pub const ABI_MIN: u32 = 1;
/// Access flag: a dummy access the 6510 makes.
pub const DUMMY: u32 = 1;
/// [`Part::flags`]: the part can hold RDY low.
pub const STEALS: u32 = 1;
/// [`Part::flags`]: the device's `next_entry` and `entry_regs` depend on this part.
pub const SCHEDULES: u32 = 2;
/// [`Device::flags`]: the device's `leave` writes the proof's memory.
pub const WRITES_MEMORY: u32 = 1;
/// [`Device::flags`]: the device drives IRQ ([`Ops::lines`]).
pub const DRIVES_IRQ: u32 = LINE_IRQ << 1;
/// [`Device::flags`]: the device drives NMI ([`Ops::lines`]).
pub const DRIVES_NMI: u32 = LINE_NMI << 1;
/// [`Device::flags`]: the device drives SO ([`Ops::lines`]).
pub const DRIVES_SO: u32 = LINE_SO << 1;
/// [`Part::banks`]: answered whatever the 6510 port holds.
pub const ALL_BANKS: u32 = 0xFF;
/// What `busy` gives where RDY is never low.
pub const NEVER: u64 = u64::MAX;
/// The most parts a device may have.
pub const MAX_PARTS: u32 = 32;

/// A part of a device: the `[lo, hi)` ranges it answers, the inputs among them, the
/// addresses whose writes may change its stalls, its canonical state's length, the parts it
/// depends on, [`STEALS`] and the 6510 port banks it is answered in.
#[repr(C)]
pub struct Part {
    pub ranges: *const u32,
    pub nranges: u32,
    pub inputs: *const u32,
    pub ninputs: u32,
    pub controls: *const u32,
    pub ncontrols: u32,
    pub canon_len: u32,
    pub deps: u32,
    pub flags: u32,
    pub banks: u32,
}

/// The proof's memory as a device's `leave` reads and writes it: RAM, never a device.
#[repr(C)]
pub struct Mem {
    pub ctx: *mut c_void,
    pub read: unsafe extern "C" fn(*mut c_void, u16) -> u8,
    pub write: unsafe extern "C" fn(*mut c_void, u16, u8),
}

impl Mem {
    /// The byte at `addr`.
    pub fn read(&self, addr: u16) -> u8 {
        // SAFETY: a view valid for the `leave` call it was handed to.
        unsafe { (self.read)(self.ctx, addr) }
    }

    /// Set the byte at `addr`.
    pub fn write(&self, addr: u16, v: u8) {
        // SAFETY: as `read`.
        unsafe { (self.write)(self.ctx, addr, v) }
    }
}

/// A device's operations; `ctx` is the instance they act on.
#[repr(C)]
pub struct Ops {
    pub clone: unsafe extern "C" fn(*const c_void) -> *mut c_void,
    pub drop: unsafe extern "C" fn(*mut c_void),
    pub read: unsafe extern "C" fn(*mut c_void, u16, u64, u32) -> u8,
    pub write: unsafe extern "C" fn(*mut c_void, u16, u8, u64, u32),
    pub ready: unsafe extern "C" fn(*mut c_void, u64) -> u64,
    pub busy: unsafe extern "C" fn(*mut c_void, u64) -> u64,
    pub steal_bound: unsafe extern "C" fn(*const c_void, u64) -> u64,
    pub enter: unsafe extern "C" fn(*mut c_void, u64),
    pub canon: unsafe extern "C" fn(*mut c_void, u32, u64, *mut u8),
    pub save: unsafe extern "C" fn(*mut c_void, *mut u8),
    pub load: unsafe extern "C" fn(*mut c_void, *const u8),
    pub leave: unsafe extern "C" fn(*mut c_void, u64, *const Mem),
    /// The next call's entry cycle from the cycle after the last `RTS`; null where the
    /// machine's periods schedule calls.
    pub next_entry: Option<unsafe extern "C" fn(*mut c_void, u64) -> u64>,
    /// A, X, Y and P a call enters with on cycle `t`; null where they carry over.
    pub entry_regs: Option<unsafe extern "C" fn(*mut c_void, u64, *mut u8)>,
    /// ABI 2: the lines the device drives on cycle `t`, advancing to it: [`LINE_IRQ`] and
    /// [`LINE_NMI`] while it holds them low, [`LINE_SO`] once per SO falling edge on or before
    /// `t`. Null where the device drives no line.
    pub lines: Option<unsafe extern "C" fn(*mut c_void, u64) -> u32>,
    /// ABI 3: the wires of the system the instance runs in and its core there
    /// ([`crate::system`]), or null as it leaves one. Null where the device uses no wires.
    pub attach: Option<unsafe extern "C" fn(*mut c_void, *const JnWires, u32)>,
}

/// What a `"jennings.device.v1"` capsule points to: a template instance and its layout.
#[repr(C)]
pub struct Device {
    pub abi: u32,
    pub size: u32,
    pub ops: *const Ops,
    pub ctx: *mut c_void,
    pub parts: *const Part,
    pub nparts: u32,
    pub save_len: u32,
    pub flags: u32,
}

/// A device model in Rust, exported through the ABI by [`export`].
pub trait Model: Clone + Send + 'static {
    fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8;
    fn write(&mut self, addr: u16, v: u8, t: u64, flags: u32);
    fn ready(&mut self, t: u64) -> u64 {
        t
    }
    fn busy(&mut self, _t: u64) -> u64 {
        NEVER
    }
    fn steal_bound(&self, _n: u64) -> u64 {
        0
    }
    fn enter(&mut self, _t: u64) {}
    fn leave(&mut self, _t: u64, _mem: &Mem) {}
    /// Whether [`Model::next_entry`] schedules the calls.
    const SCHEDULES: bool = false;
    fn next_entry(&mut self, t: u64) -> u64 {
        t
    }
    /// Whether [`Model::leave`] writes the proof's memory.
    const WRITES_MEMORY: bool = false;
    /// Whether [`Model::entry_regs`] gives the entry registers.
    const REGS: bool = false;
    fn entry_regs(&mut self, _t: u64) -> [u8; 4] {
        [0; 4]
    }
    /// The lines [`Model::lines`] drives ([`LINE_IRQ`], [`LINE_NMI`], [`LINE_SO`]).
    const LINES: u32 = 0;
    /// [`Ops::lines`].
    fn lines(&mut self, _t: u64) -> u32 {
        0
    }
    /// Whether [`Model::attach`] takes the wires.
    const WIRES: bool = false;
    /// [`Ops::attach`]: the device's view of the wires, None as it leaves them.
    fn attach(&mut self, _wire: Option<Wire>) {}
    fn canon(&mut self, part: u32, t: u64, out: &mut [u8]);
    fn save(&self, out: &mut [u8]);
    fn load(&mut self, state: &[u8]);
}

/// A part as [`export`] takes it.
#[derive(Clone, Debug, Default)]
pub struct PartSpec {
    pub ranges: Vec<(u32, u32)>,
    pub inputs: Vec<(u32, u32)>,
    pub controls: Vec<(u32, u32)>,
    pub canon_len: u32,
    pub deps: u32,
    pub steals: bool,
    /// [`SCHEDULES`].
    pub schedules: bool,
    /// [`Part::banks`]; 0 is taken as [`ALL_BANKS`].
    pub banks: u8,
}

/// A [`Device`] with the memory it points to, released with it.
pub struct Exported {
    device: Device,
    _parts: Vec<Part>,
    _spans: Vec<Vec<u32>>,
    drop_ctx: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: the template is only cloned and asked for bounds, which take it by shared reference.
unsafe impl Send for Exported {}
unsafe impl Sync for Exported {}

impl Exported {
    /// The device, valid while `self` lives.
    pub fn device(&self) -> *const Device {
        &self.device
    }
}

impl Drop for Exported {
    fn drop(&mut self) {
        // SAFETY: the template was made by `export` and is released once, here.
        unsafe { (self.drop_ctx)(self.device.ctx) }
    }
}

/// A [`Model`] with the lengths of its buffers, as an exported instance holds it.
#[derive(Clone)]
struct Held<M> {
    model: M,
    canon: Vec<usize>,
    save: usize,
}

unsafe fn held<'a, M>(ctx: *mut c_void) -> &'a mut Held<M> {
    &mut *(ctx as *mut Held<M>)
}

unsafe extern "C" fn m_clone<M: Model>(ctx: *const c_void) -> *mut c_void {
    Box::into_raw(Box::new((*(ctx as *const Held<M>)).clone())) as *mut c_void
}
unsafe extern "C" fn m_drop<M: Model>(ctx: *mut c_void) {
    drop(Box::from_raw(ctx as *mut Held<M>));
}
unsafe extern "C" fn m_read<M: Model>(ctx: *mut c_void, a: u16, t: u64, f: u32) -> u8 {
    held::<M>(ctx).model.read(a, t, f)
}
unsafe extern "C" fn m_write<M: Model>(ctx: *mut c_void, a: u16, v: u8, t: u64, f: u32) {
    held::<M>(ctx).model.write(a, v, t, f)
}
unsafe extern "C" fn m_ready<M: Model>(ctx: *mut c_void, t: u64) -> u64 {
    held::<M>(ctx).model.ready(t)
}
unsafe extern "C" fn m_busy<M: Model>(ctx: *mut c_void, t: u64) -> u64 {
    held::<M>(ctx).model.busy(t)
}
unsafe extern "C" fn m_bound<M: Model>(ctx: *const c_void, n: u64) -> u64 {
    (*(ctx as *const Held<M>)).model.steal_bound(n)
}
unsafe extern "C" fn m_enter<M: Model>(ctx: *mut c_void, t: u64) {
    held::<M>(ctx).model.enter(t)
}
unsafe extern "C" fn m_leave<M: Model>(ctx: *mut c_void, t: u64, mem: *const Mem) {
    held::<M>(ctx).model.leave(t, &*mem)
}
unsafe extern "C" fn m_next<M: Model>(ctx: *mut c_void, t: u64) -> u64 {
    held::<M>(ctx).model.next_entry(t)
}
unsafe extern "C" fn m_regs<M: Model>(ctx: *mut c_void, t: u64, out: *mut u8) {
    let regs = held::<M>(ctx).model.entry_regs(t);
    std::slice::from_raw_parts_mut(out, 4).copy_from_slice(&regs);
}
unsafe extern "C" fn m_lines<M: Model>(ctx: *mut c_void, t: u64) -> u32 {
    held::<M>(ctx).model.lines(t)
}
unsafe extern "C" fn m_attach<M: Model>(ctx: *mut c_void, w: *const JnWires, core: u32) {
    let wire = (!w.is_null()).then_some(Wire { w, core });
    held::<M>(ctx).model.attach(wire)
}
unsafe extern "C" fn m_canon<M: Model>(ctx: *mut c_void, part: u32, t: u64, out: *mut u8) {
    let h = held::<M>(ctx);
    let len = h.canon[part as usize];
    h.model
        .canon(part, t, std::slice::from_raw_parts_mut(out, len));
}
unsafe extern "C" fn m_save<M: Model>(ctx: *mut c_void, out: *mut u8) {
    let h = held::<M>(ctx);
    h.model.save(std::slice::from_raw_parts_mut(out, h.save))
}
unsafe extern "C" fn m_load<M: Model>(ctx: *mut c_void, state: *const u8) {
    let h = held::<M>(ctx);
    h.model.load(std::slice::from_raw_parts(state, h.save))
}

/// The ops of a [`Model`] `M`.
fn ops_of<M: Model>() -> &'static Ops {
    struct Of<M>(std::marker::PhantomData<M>);
    impl<M: Model> Of<M> {
        const OPS: Ops = Ops {
            clone: m_clone::<M>,
            drop: m_drop::<M>,
            read: m_read::<M>,
            write: m_write::<M>,
            ready: m_ready::<M>,
            busy: m_busy::<M>,
            steal_bound: m_bound::<M>,
            enter: m_enter::<M>,
            canon: m_canon::<M>,
            save: m_save::<M>,
            load: m_load::<M>,
            leave: m_leave::<M>,
            next_entry: if M::SCHEDULES {
                Some(m_next::<M>)
            } else {
                None
            },
            entry_regs: if M::REGS { Some(m_regs::<M>) } else { None },
            lines: if M::LINES != 0 {
                Some(m_lines::<M>)
            } else {
                None
            },
            attach: if M::WIRES { Some(m_attach::<M>) } else { None },
        };
    }
    &Of::<M>::OPS
}

/// `model` exported as a template [`Device`] with `parts` and `save_len` bytes of saved state.
pub fn export<M: Model>(model: M, parts: &[PartSpec], save_len: u32) -> Box<Exported> {
    let mut spans = Vec::new();
    for p in parts {
        spans.push(
            p.ranges
                .iter()
                .flat_map(|&(l, h)| [l, h])
                .collect::<Vec<u32>>(),
        );
        spans.push(
            p.inputs
                .iter()
                .flat_map(|&(l, h)| [l, h])
                .collect::<Vec<u32>>(),
        );
        spans.push(
            p.controls
                .iter()
                .flat_map(|&(l, h)| [l, h])
                .collect::<Vec<u32>>(),
        );
    }
    let raw: Vec<Part> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| Part {
            ranges: spans[3 * i].as_ptr(),
            nranges: p.ranges.len() as u32,
            inputs: spans[3 * i + 1].as_ptr(),
            ninputs: p.inputs.len() as u32,
            controls: spans[3 * i + 2].as_ptr(),
            ncontrols: p.controls.len() as u32,
            canon_len: p.canon_len,
            deps: p.deps,
            flags: (if p.steals { STEALS } else { 0 }) | (if p.schedules { SCHEDULES } else { 0 }),
            banks: if p.banks == 0 {
                ALL_BANKS
            } else {
                p.banks as u32
            },
        })
        .collect();
    let ops = ops_of::<M>();
    Box::new(Exported {
        device: Device {
            abi: ABI,
            size: std::mem::size_of::<Device>() as u32,
            ops,
            ctx: Box::into_raw(Box::new(Held {
                model,
                canon: parts.iter().map(|p| p.canon_len as usize).collect(),
                save: save_len as usize,
            })) as *mut c_void,
            parts: raw.as_ptr(),
            nparts: raw.len() as u32,
            save_len,
            flags: (if M::WRITES_MEMORY { WRITES_MEMORY } else { 0 }) | (M::LINES & 7) << 1,
        },
        _parts: raw,
        _spans: spans,
        drop_ctx: ops.drop,
    })
}

/// One opcode's bus cycles, as `jennings.machine.timing` gives them.
pub struct Timing {
    pub n: u8,
    pub cross: bool,
    pub at: &'static [u8],
    pub data: u8,
    pub writes: u8,
    pub dummy: u8,
    pub dummy_cross: bool,
    pub zdummy: u8,
    pub rmw: bool,
    pub index: u8,
    pub mode: u8,
}

const NONE: u8 = 0xFF;
const ZP: u8 = 2;
const ZPY: u8 = 4;
const ABS: u8 = 5;
const ABSY: u8 = 7;
const INDX: u8 = 8;
const INDY: u8 = 9;

/// The bus cycles of opcode `op`.
pub fn timing(op: u8) -> &'static Timing {
    &TIMING[op as usize]
}

/// The bus cycle, counted from the instruction's first, of the instruction's access of `addr`
/// (a write where `write`), `cpu` its registers as at its start ([`Cpu::op`] the opcode; `$00`
/// through an interrupt sequence) and `peek` reading memory as it stands. An access the
/// instruction does not make falls on its last cycle; one of its own pointer bytes is placed
/// on the pointer's cycle.
pub fn access_offset(cpu: &Cpu, addr: u16, write: bool, mut peek: impl FnMut(u16) -> u8) -> u32 {
    let tm = &TIMING[cpu.op as usize];
    let last = (tm.n as u32).saturating_sub(1);
    let at = |k: usize| tm.at.get(k).map_or(last, |&c| c as u32);
    let b1 = peek(cpu.pc.wrapping_add(1));
    if tm.data != NONE {
        let ptr = match tm.mode {
            INDX => Some(b1.wrapping_add(cpu.x)),
            INDY => Some(b1),
            _ => None,
        };
        if let Some(z) = ptr.filter(|_| !write) {
            if addr == z as u16 || addr == z.wrapping_add(1) as u16 {
                return at((addr != z as u16) as usize);
            }
        }
        let d = tm.data as usize;
        if write {
            return at(d + tm.rmw as usize);
        }
        if !tm.cross {
            return at(d);
        }
        let (lo, hi) = match ptr {
            Some(z) => (z as u16, z.wrapping_add(1) as u16),
            None => (cpu.pc.wrapping_add(1), cpu.pc.wrapping_add(2)),
        };
        let base = peek(lo) as u16 | (peek(hi) as u16) << 8;
        let idx = if tm.index == 1 { cpu.x } else { cpu.y } as u16;
        return at(d) + ((base ^ base.wrapping_add(idx)) & 0xFF00 != 0) as u32;
    }
    let page1 = |d: i32| 0x100 | (cpu.sp as i32 + d) as u8 as u16;
    let k = match cpu.op {
        0x00 if addr >= 0xFFFA => Some(3 + (addr & 1) as usize),
        0x00 | 0x08 | 0x20 | 0x48 => (0..3).position(|i| addr == page1(-i)),
        0x28 | 0x40 | 0x60 | 0x68 => (1..4).position(|i| addr == page1(i)),
        0x6C => {
            let p = b1 as u16 | (peek(cpu.pc.wrapping_add(2)) as u16) << 8;
            [p, p & 0xFF00 | p.wrapping_add(1) & 0xFF]
                .iter()
                .position(|&a| a == addr)
        }
        _ => None,
    };
    k.map_or(last, at)
}

/// A part of a [`Machine`].
struct Flat {
    dev: usize,
    part: u32,
    len: usize,
    /// This part and every part it depends on, transitively.
    closure: Vec<usize>,
    steals: bool,
    schedules: bool,
    banks: u8,
}

/// Where the devices' parts are: built from the templates alone.
pub struct Layout {
    map: Box<[u16]>,
    parts: Vec<Flat>,
    inputs: AddrSet,
    answered: AddrSet,
    controls: AddrSet,
    banked: bool,
    scheduler: Option<usize>,
    regs: Option<usize>,
    writes: Vec<bool>,
    /// Per device, the lines it drives.
    drives: Vec<u32>,
}

fn pairs(p: *const u32, n: u32) -> Vec<(u32, u32)> {
    if n == 0 {
        return Vec::new();
    }
    // SAFETY: the device guarantees `n` pairs at `p`.
    let s = unsafe { std::slice::from_raw_parts(p, 2 * n as usize) };
    s.chunks(2).map(|c| (c[0], c[1])).collect()
}

impl Layout {
    /// The layout of `devices`; an error where one is malformed or parts overlap.
    ///
    /// # Safety
    /// Each pointer is a [`Device`] that stays valid while the layout is used.
    pub unsafe fn of(devices: &[*const Device]) -> Result<Layout, String> {
        let mut out = Layout {
            map: vec![0; 0x10000].into_boxed_slice(),
            parts: Vec::new(),
            inputs: AddrSet::default(),
            answered: AddrSet::default(),
            controls: AddrSet::default(),
            banked: false,
            scheduler: None,
            regs: None,
            writes: Vec::new(),
            drives: Vec::new(),
        };
        for (d, &dp) in devices.iter().enumerate() {
            let dev = &*dp;
            let known = (ABI_MIN..=ABI).contains(&dev.abi);
            if !known || dev.size != std::mem::size_of::<Device>() as u32 {
                return Err(format!("device {d}: ABI {} size {}", dev.abi, dev.size));
            }
            let lines = if dev.abi >= 2 { (*dev.ops).lines } else { None };
            let drives = dev.flags >> 1 & 7;
            if drives != 0 && lines.is_none() {
                return Err(format!("device {d}: drives a line without lines"));
            }
            out.drives.push(drives);
            if dev.nparts > MAX_PARTS {
                return Err(format!("device {d}: more than {MAX_PARTS} parts"));
            }
            let first = out.parts.len();
            let parts = std::slice::from_raw_parts(dev.parts, dev.nparts as usize);
            let schedules = (*dev.ops).next_entry.is_some();
            if schedules && out.scheduler.replace(d).is_some() {
                return Err(format!("device {d}: a second device schedules the calls"));
            }
            out.writes.push(dev.flags & WRITES_MEMORY != 0);
            let regs = (*dev.ops).entry_regs.is_some();
            if regs && out.regs.replace(d).is_some() {
                return Err(format!("device {d}: a second device gives entry registers"));
            }
            if !schedules && !regs && parts.iter().any(|p| p.flags & SCHEDULES != 0) {
                return Err(format!(
                    "device {d}: a part schedules without next_entry or entry_regs"
                ));
            }
            for (i, p) in parts.iter().enumerate() {
                if p.deps >> dev.nparts != 0 && dev.nparts < 32 {
                    return Err(format!("device {d} part {i}: deps name no part"));
                }
                let flat = out.parts.len() + 1;
                for (lo, hi) in pairs(p.ranges, p.nranges) {
                    if lo > hi || hi > 0x10000 {
                        return Err(format!("device {d} part {i}: bad range"));
                    }
                    for a in lo..hi {
                        if out.map[a as usize] != 0 {
                            return Err(format!("address ${a:04X} answered twice"));
                        }
                        out.map[a as usize] = flat as u16;
                        out.answered.insert(a as u16);
                    }
                }
                for (lo, hi) in pairs(p.inputs, p.ninputs) {
                    for a in lo..hi.min(0x10000) {
                        if out.map[a as usize] as usize != flat {
                            return Err(format!("input ${a:04X} outside its part's ranges"));
                        }
                        out.inputs.insert(a as u16);
                    }
                }
                if p.flags & STEALS != 0 {
                    for (lo, hi) in pairs(p.controls, p.ncontrols) {
                        out.controls.insert_range(lo, hi);
                    }
                }
                if p.banks & 0xFF == 0 || p.banks > 0xFF {
                    return Err(format!("device {d} part {i}: banks name no bank"));
                }
                let low = pairs(p.ranges, p.nranges)
                    .iter()
                    .any(|&(lo, hi)| lo < 2 && hi > lo);
                if p.banks != ALL_BANKS && low {
                    return Err(format!("device {d} part {i}: banked over the 6510 port"));
                }
                out.banked |= p.banks != ALL_BANKS;
                out.parts.push(Flat {
                    dev: d,
                    part: i as u32,
                    len: p.canon_len as usize,
                    closure: Vec::new(),
                    steals: p.flags & STEALS != 0,
                    schedules: p.flags & SCHEDULES != 0,
                    banks: p.banks as u8,
                });
            }
            for i in 0..parts.len() {
                let mut seen = vec![false; parts.len()];
                let mut todo = vec![i];
                while let Some(j) = todo.pop() {
                    if std::mem::replace(&mut seen[j], true) {
                        continue;
                    }
                    for (q, s) in seen.iter().enumerate() {
                        if parts[j].deps >> q & 1 != 0 && !s {
                            todo.push(q);
                        }
                    }
                }
                let closure = (0..parts.len()).filter(|&q| seen[q]).map(|q| first + q);
                out.parts[first + i].closure = closure.collect();
            }
        }
        Ok(out)
    }

    /// Whether `addr` is answered by a device.
    pub fn answers(&self, addr: u16) -> bool {
        self.answered.contains(addr)
    }

    /// Whether `addr` is a device's input.
    pub fn input(&self, addr: u16) -> bool {
        self.inputs.contains(addr)
    }

    /// Whether runs without the devices cannot stand for their calls: a device gives the entry
    /// registers or writes memory as calls leave.
    pub fn hosted(&self) -> bool {
        self.regs.is_some() || self.writes.contains(&true)
    }

    /// The device whose `entry_regs` gives the entry registers, if any.
    pub fn regs(&self) -> Option<usize> {
        self.regs
    }

    /// The device whose `next_entry` schedules the calls, if any.
    pub fn scheduler(&self) -> Option<usize> {
        self.scheduler
    }

    /// Whether a write to `addr` may change a stealing part's stalls.
    pub fn control(&self, addr: u16) -> bool {
        self.controls.contains(addr)
    }

    /// The lines the devices drive, together.
    pub fn drives(&self) -> u32 {
        self.drives.iter().fold(0, |a, d| a | d)
    }
}

/// The proof's memory under a [`Mem`] handed to `leave`.
struct View<'r, B: Bus> {
    ram: &'r mut B,
    driven: Vec<(u16, u8, u8)>,
    driver: std::collections::BTreeSet<u32>,
    allowed: bool,
    refused: bool,
}

unsafe extern "C" fn view_read<B: Bus>(ctx: *mut c_void, addr: u16) -> u8 {
    let v = &mut *(ctx as *mut View<B>);
    v.driver.insert(addr as u32);
    v.ram.peek(addr)
}

unsafe extern "C" fn view_write<B: Bus>(ctx: *mut c_void, addr: u16, value: u8) {
    let v = &mut *(ctx as *mut View<B>);
    if !v.allowed {
        v.refused = true;
        return;
    }
    v.driver.insert(1 << 16 | addr as u32);
    let old = v.ram.peek(addr);
    v.driven.push((addr, old, value));
    v.ram.poke(addr, value);
}

/// A clone of a template, dropped with it.
struct Instance {
    ops: *const Ops,
    ctx: *mut c_void,
    save_len: usize,
    lines: Option<unsafe extern "C" fn(*mut c_void, u64) -> u32>,
    attach: Option<unsafe extern "C" fn(*mut c_void, *const JnWires, u32)>,
    drives: u32,
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: made by the template's clone; dropped once.
        unsafe { ((*self.ops).drop)(self.ctx) }
    }
}

/// The devices of one run, the call schedule and what the run has made relevant.
pub struct Machine {
    devs: Vec<Instance>,
    layout: Layout,
    relevant: Vec<bool>,
    grew: bool,
    stealers: Vec<usize>,
    /// The lines any device drives.
    drives: u32,
    period: Vec<u64>,
    next: u64,
    k: u64,
    offset: u64,
    busy: Option<u64>,
    /// Device accesses, dummy ones included.
    pub accesses: u64,
    /// Device reads among them.
    pub reads: u64,
    /// Cycles RDY stalled the CPU.
    pub stolen: u64,
    /// Whether a load reached an input in a bank its part answers in, since last taken.
    pub read_input: bool,
    /// A, X, Y and P the call entered last enters with, where a device gives them.
    pub regs: Option<[u8; 4]>,
    /// `(addr, old, new)` of the writes devices made to the proof's memory in `leave`, since
    /// last taken.
    pub driven: Vec<(u16, u8, u8)>,
    /// `store << 16 | addr` of every access devices made to the proof's memory in `leave`.
    pub driver: std::collections::BTreeSet<u32>,
    /// Whether a device without [`WRITES_MEMORY`] tried to write memory in `leave`.
    pub refused: bool,
}

// SAFETY: instances are owned by this machine and called from one thread at a time.
unsafe impl Send for Machine {}

impl Machine {
    /// Fresh clones of `devices`, the first call entering on cycle `entry` and each next one
    /// `period` cycles later (taken in turn), or where the scheduling device's `next_entry`
    /// puts it.
    ///
    /// # Safety
    /// As [`Layout::of`].
    pub unsafe fn new(
        devices: &[*const Device],
        period: &[u64],
        entry: u64,
    ) -> Result<Self, String> {
        let layout = Layout::of(devices)?;
        if layout.scheduler.is_none() && (period.is_empty() || period.contains(&0)) {
            return Err("periods must be positive".into());
        }
        let devs: Vec<Instance> = devices
            .iter()
            .zip(&layout.drives)
            .map(|(&d, &drives)| {
                let d = &*d;
                Instance {
                    ops: d.ops,
                    ctx: ((*d.ops).clone)(d.ctx),
                    save_len: d.save_len as usize,
                    lines: if drives != 0 { (*d.ops).lines } else { None },
                    attach: if d.abi >= 3 { (*d.ops).attach } else { None },
                    drives,
                }
            })
            .collect();
        let mut stealers: Vec<usize> = layout
            .parts
            .iter()
            .filter(|p| p.steals)
            .map(|p| p.dev)
            .collect();
        stealers.dedup();
        let drives = layout.drives();
        let mut m = Machine {
            devs,
            relevant: vec![false; layout.parts.len()],
            layout,
            grew: false,
            stealers,
            drives,
            period: period.to_vec(),
            next: entry,
            k: 0,
            offset: 0,
            busy: None,
            accesses: 0,
            reads: 0,
            stolen: 0,
            read_input: false,
            regs: None,
            driven: Vec::new(),
            driver: Default::default(),
            refused: false,
        };
        for p in 0..m.layout.parts.len() {
            if m.layout.parts[p].steals || m.layout.parts[p].schedules {
                m.relate(p);
            }
        }
        m.grew = false;
        Ok(m)
    }

    /// The layout of the devices.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Attach the devices that use wires to `w` as `core`'s, or detach them where `w` is null.
    ///
    /// # Safety
    /// `w` is null or a [`JnWires`] that outlives the devices' use of it.
    pub unsafe fn attach(&mut self, w: *const JnWires, core: u32) {
        for d in &self.devs {
            if let Some(f) = d.attach {
                // SAFETY: an owned instance whose ops have `attach`.
                unsafe { f(d.ctx, w, core) };
            }
        }
    }

    /// Whether any device uses wires.
    pub fn wired(&self) -> bool {
        self.devs.iter().any(|d| d.attach.is_some())
    }

    /// The machine cycle at the CPU's cycle count `cycles`.
    #[inline(always)]
    pub fn time(&self, cycles: u64) -> u64 {
        cycles.wrapping_add(self.offset)
    }

    /// Whether `addr` is in a part's ranges, whatever the banks.
    #[inline(always)]
    pub fn ranged(&self, addr: u16) -> bool {
        self.layout.map[addr as usize] != 0
    }

    /// Whether `addr` is answered by a device with the 6510 port's effective bits `bank`.
    #[inline(always)]
    pub fn mapped(&self, addr: u16, bank: u8) -> bool {
        match self.layout.map[addr as usize] {
            0 => false,
            p => self.layout.parts[p as usize - 1].banks >> bank & 1 != 0,
        }
    }

    /// Whether any part is answered in some banks only.
    #[inline(always)]
    pub fn banked(&self) -> bool {
        self.layout.banked
    }

    /// Whether any device can stall the CPU.
    pub fn steals(&self) -> bool {
        !self.stealers.is_empty()
    }

    /// The lines any device drives.
    #[inline(always)]
    pub fn drives(&self) -> u32 {
        self.drives
    }

    /// The `which` lines the devices drive on machine cycle `t` ([`Ops::lines`]), OR'd.
    pub fn lines(&mut self, t: u64, which: u32) -> u32 {
        let mut out = 0;
        for d in &self.devs {
            if d.drives & which != 0 {
                let f = d.lines.expect("a driving device has lines");
                // SAFETY: an owned instance whose ops have `lines`.
                out |= unsafe { f(d.ctx, t) } & d.drives;
            }
        }
        out & which
    }

    fn relate(&mut self, p: usize) {
        for i in 0..self.layout.parts[p].closure.len() {
            let q = self.layout.parts[p].closure[i];
            if !self.relevant[q] {
                self.relevant[q] = true;
                self.grew = true;
            }
        }
    }

    /// A call enters with the CPU's cycle count at `cycles`.
    pub fn enter(&mut self, cycles: u64) {
        let t = self.next;
        self.offset = t.wrapping_sub(cycles);
        for d in &self.devs {
            // SAFETY: an owned instance.
            unsafe { ((*d.ops).enter)(d.ctx, t) };
        }
        if let Some(r) = self.layout.regs {
            let d = &self.devs[r];
            let mut regs = [0u8; 4];
            // SAFETY: an owned instance whose ops have `entry_regs`, and a 4-byte buffer.
            unsafe { ((*d.ops).entry_regs.expect("regs"))(d.ctx, t, regs.as_mut_ptr()) };
            self.regs = Some(regs);
        }
        if self.layout.scheduler.is_none() {
            let k = (self.k % self.period.len() as u64) as usize;
            self.next = t.wrapping_add(self.period[k]);
        }
        self.k += 1;
        self.busy = None;
    }

    /// A call returns with the CPU's cycle count at `cycles`, just past its final `RTS`; the
    /// devices read and write the proof's memory `ram` (`(addr, old, new)` of each write is
    /// added to [`Machine::driven`]).
    pub fn leave<B: Bus>(&mut self, cycles: u64, ram: &mut B) {
        let t = self.time(cycles);
        let mut view = View {
            ram,
            driven: std::mem::take(&mut self.driven),
            driver: std::mem::take(&mut self.driver),
            allowed: false,
            refused: false,
        };
        for (i, d) in self.devs.iter().enumerate() {
            view.allowed = self.layout.writes[i];
            let mem = Mem {
                ctx: &mut view as *mut View<B> as *mut c_void,
                read: view_read::<B>,
                write: view_write::<B>,
            };
            // SAFETY: an owned instance, and a view that outlives the call.
            unsafe { ((*d.ops).leave)(d.ctx, t, &mem) };
        }
        self.refused |= view.refused;
        (self.driven, self.driver) = (view.driven, view.driver);
        if let Some(s) = self.layout.scheduler {
            let d = &self.devs[s];
            // SAFETY: an owned instance whose ops have `next_entry`.
            let next = unsafe { ((*d.ops).next_entry.expect("scheduler"))(d.ctx, t) };
            self.next = next.max(t);
        }
        self.busy = None;
    }

    /// Append the state the next call enters with: each relevant part's canonical bytes at
    /// its entry cycle, and the schedule's phase where periods schedule calls and there are
    /// more than one.
    pub fn state(&mut self, out: &mut Vec<u8>) {
        let t = self.next;
        for (p, f) in self.layout.parts.iter().enumerate() {
            if !self.relevant[p] {
                continue;
            }
            let at = out.len();
            out.resize(at + f.len, 0);
            let d = &self.devs[f.dev];
            // SAFETY: an owned instance and a buffer of the part's length.
            unsafe { ((*d.ops).canon)(d.ctx, f.part, t, out[at..].as_mut_ptr()) };
        }
        if self.layout.scheduler.is_none() && self.period.len() > 1 {
            let phase = self.k % self.period.len() as u64;
            out.extend_from_slice(&phase.to_le_bytes());
        }
        self.busy = None;
    }

    /// Everything needed to put the run back where it is.
    pub fn save(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        for v in [self.next, self.k, self.offset] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for d in &self.devs {
            let at = out.len();
            out.resize(at + d.save_len, 0);
            // SAFETY: an owned instance and a buffer of its save length.
            unsafe { ((*d.ops).save)(d.ctx, out[at..].as_mut_ptr()) };
        }
        out
    }

    /// Put back what [`Machine::save`] gave.
    pub fn load(&mut self, s: &[u8]) {
        let word = |i: usize| u64::from_le_bytes(s[8 * i..8 * i + 8].try_into().expect("8"));
        (self.next, self.k, self.offset) = (word(0), word(1), word(2));
        let mut at = 24;
        for d in &self.devs {
            // SAFETY: an owned instance and a buffer of its save length.
            unsafe { ((*d.ops).load)(d.ctx, s[at..].as_ptr()) };
            at += d.save_len;
        }
        self.busy = None;
    }

    /// Whether a part became relevant since last asked.
    pub fn take_grew(&mut self) -> bool {
        std::mem::take(&mut self.grew)
    }

    /// The relevant parts, as `(device, part)`.
    pub fn relevant(&self) -> Vec<(usize, u32)> {
        let parts = self.layout.parts.iter().enumerate();
        parts
            .filter(|&(p, _)| self.relevant[p])
            .map(|(_, f)| (f.dev, f.part))
            .collect()
    }

    /// The device read of `addr` on cycle `t`.
    pub fn read(&mut self, addr: u16, t: u64, flags: u32) -> u8 {
        let p = self.layout.map[addr as usize] as usize - 1;
        if !self.relevant[p] {
            self.relate(p);
        }
        self.accesses += 1;
        self.reads += 1;
        self.busy = None;
        let d = &self.devs[self.layout.parts[p].dev];
        // SAFETY: an owned instance.
        unsafe { ((*d.ops).read)(d.ctx, addr, t, flags) }
    }

    /// The device write of `v` to `addr` on cycle `t`.
    pub fn write(&mut self, addr: u16, v: u8, t: u64, flags: u32) {
        let p = self.layout.map[addr as usize] as usize - 1;
        self.accesses += 1;
        self.busy = None;
        let d = &self.devs[self.layout.parts[p].dev];
        // SAFETY: an owned instance.
        unsafe { ((*d.ops).write)(d.ctx, addr, v, t, flags) }
    }

    /// The first cycle from `t` on which every stealing device lets a read go ahead.
    pub fn ready(&mut self, t: u64) -> u64 {
        let mut t = t;
        loop {
            let before = t;
            for &s in &self.stealers {
                let d = &self.devs[s];
                // SAFETY: an owned instance.
                t = unsafe { ((*d.ops).ready)(d.ctx, t) };
            }
            if t == before {
                return t;
            }
        }
    }

    /// The first cycle from `t` on which some device may hold RDY low.
    pub fn busy(&mut self, t: u64) -> u64 {
        if let Some(b) = self.busy {
            if b >= t {
                return b;
            }
        }
        let mut b = NEVER;
        for &s in &self.stealers {
            let d = &self.devs[s];
            // SAFETY: an owned instance.
            b = b.min(unsafe { ((*d.ops).busy)(d.ctx, t) });
        }
        self.busy = (b > t).then_some(b);
        b
    }

    /// The most cycles the devices steal while the CPU runs `n` of its own.
    pub fn steal_bound(&self, n: u64) -> u64 {
        let each = self
            .devs
            .iter()
            .map(|d| unsafe { ((*d.ops).steal_bound)(d.ctx, n) });
        each.fold(0u64, |s, b| s.saturating_add(b))
    }

    /// The largest `m` with `m + steal_bound(m) <= max_cycles`.
    pub fn cap(&self, max_cycles: u64) -> u64 {
        let (mut lo, mut hi) = (0u64, max_cycles);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if mid.saturating_add(self.steal_bound(mid)) <= max_cycles {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }
}

/// `inner` with the addresses `m` answers sent to its devices, each access on its 6510 bus
/// cycle, and the cycles RDY stalls added to each instruction ([`Bus::settle`]).
pub struct DevBus<'a, B: Bus> {
    inner: &'a mut B,
    pub m: &'a mut Machine,
    tm: &'static Timing,
    t0: u64,
    t: u64,
    ci: u32,
    k: usize,
    pc: u16,
    base: u16,
    idx: u8,
    ptr: [u8; 2],
    old: u8,
    quiet: bool,
    inst: bool,
    unit: bool,
    /// The lines as the instruction polled them, where a device access after its poll point
    /// made the bus ask early.
    polled: Option<u32>,
}

impl<'a, B: Bus> DevBus<'a, B> {
    pub fn new(inner: &'a mut B, m: &'a mut Machine) -> Self {
        DevBus {
            inner,
            m,
            tm: &TIMING[0xEA],
            t0: 0,
            t: 0,
            ci: 0,
            k: 0,
            pc: 0,
            base: 0,
            idx: 0,
            ptr: [0; 2],
            old: 0,
            quiet: true,
            inst: false,
            unit: false,
            polled: None,
        }
    }

    /// The bus the devices sit over.
    pub fn inner(&mut self) -> &mut B {
        self.inner
    }

    #[inline(always)]
    fn writes(&self, i: u32) -> bool {
        i < 8 && self.tm.writes >> i & 1 != 0
    }

    /// Whether no device can stall the rest of the instruction.
    fn settle_quiet(&mut self) {
        let end = self.t0 + self.tm.n as u64 + 3;
        self.quiet = self.m.stealers.is_empty() || self.m.busy(self.t) >= end;
    }

    /// The machine cycle of the instruction's bus cycle `i`, read cycles before it stalled.
    #[inline]
    fn cycle(&mut self, i: u32) -> u64 {
        if self.quiet {
            if i >= self.ci {
                self.ci = i + 1;
                self.t = self.t0 + i as u64 + 1;
            }
            return self.t0 + i as u64;
        }
        while self.ci < i {
            if !self.writes(self.ci) {
                self.t = self.m.ready(self.t);
            }
            self.t += 1;
            self.ci += 1;
        }
        if self.ci > i {
            return self.t - 1;
        }
        if !self.writes(i) {
            self.t = self.m.ready(self.t);
        }
        let at = self.t;
        self.t += 1;
        self.ci = i + 1;
        at
    }

    fn crossed(&self) -> bool {
        let base = if self.tm.mode == INDY {
            u16::from_le_bytes(self.ptr)
        } else {
            self.base
        };
        (base ^ base.wrapping_add(self.idx as u16)) & 0xFF00 != 0
    }

    /// The bus cycle of the access being made, and its index in the instruction.
    #[inline]
    fn slot(&mut self) -> (usize, u32) {
        let (k, tm) = (self.k, self.tm);
        self.k += 1;
        let i = match tm.at.get(k) {
            Some(&c) => c as u32 + (tm.cross && k + 1 == tm.at.len() && self.crossed()) as u32,
            None => (tm.n as u32).saturating_sub(1),
        };
        (k, i)
    }

    /// The dummy reads the 6510 makes before access `k`.
    #[inline]
    fn dummies(&mut self, k: usize) {
        let tm = self.tm;
        if k == 0 && tm.zdummy != NONE {
            let a = self.base & 0xFF;
            if self.routed(a) {
                let t = self.cycle(tm.zdummy as u32);
                self.hit();
                self.m.read(a, t, DUMMY);
                self.done();
            }
        }
        if k == tm.data as usize && tm.dummy != NONE && (!tm.dummy_cross || self.crossed()) {
            let base = if tm.mode == INDY {
                u16::from_le_bytes(self.ptr)
            } else {
                self.base
            };
            let a = base & 0xFF00 | base.wrapping_add(self.idx as u16) & 0xFF;
            if self.routed(a) {
                let t = self.cycle(tm.dummy as u32);
                self.hit();
                self.m.read(a, t, DUMMY);
                self.done();
            }
        }
    }

    /// Whether `addr` reaches a device with the 6510 port as it is.
    #[inline(always)]
    fn routed(&mut self, addr: u16) -> bool {
        if !self.m.ranged(addr) {
            return false;
        }
        let bank = match self.m.banked() {
            true => (self.inner.peek(1) | !self.inner.peek(0)) & 7,
            false => 0,
        };
        self.m.mapped(addr, bank)
    }

    #[inline]
    fn hit(&mut self) {
        self.inst = true;
        self.unit = true;
    }

    /// Before a device access on bus cycle `i`: where that is the instruction's last cycle and
    /// a device drives IRQ, NMI or SO, ask for the lines on its poll cycle first, so each
    /// device sees its calls in cycle order.
    #[inline]
    fn before(&mut self, i: u32) {
        if self.m.drives == 0 || self.polled.is_some() {
            return;
        }
        let n = self.tm.n as u32 + (self.tm.cross && self.crossed()) as u32;
        if i + 1 >= n {
            let t = self.cycle(n.saturating_sub(2));
            self.polled = Some(self.m.lines(t, LINE_IRQ | LINE_NMI | LINE_SO));
        }
    }

    /// After a device access: whether the rest of the instruction can still not stall.
    #[inline]
    fn done(&mut self) {
        if self.quiet && !self.m.stealers.is_empty() {
            self.settle_quiet();
        }
    }

    #[inline]
    fn on_load(&mut self, addr: u16, ram: impl FnOnce(&mut B) -> u8) -> u8 {
        let (k, i) = self.slot();
        self.dummies(k);
        let v = if self.routed(addr) {
            self.before(i);
            let t = self.cycle(i);
            self.hit();
            let v = self.m.read(addr, t, 0);
            self.done();
            v
        } else {
            ram(self.inner)
        };
        if self.tm.mode == INDY && k < 2 {
            self.ptr[k] = v;
        }
        if self.tm.rmw && k == self.tm.data as usize {
            self.old = v;
        }
        v
    }

    #[inline]
    fn on_store(&mut self, addr: u16, v: u8, ram: impl FnOnce(&mut B, u8)) {
        let (k, i) = self.slot();
        self.dummies(k);
        if self.routed(addr) {
            self.before(i);
            if self.tm.rmw && k == self.tm.data as usize + 1 {
                let t = self.cycle(i - 1);
                self.m.write(addr, self.old, t, DUMMY);
            }
            let t = self.cycle(i);
            self.hit();
            self.m.write(addr, v, t, 0);
            self.done();
        } else {
            ram(self.inner, v)
        }
    }
}

impl<B: Bus> Bus for DevBus<'_, B> {
    const DEVICES: bool = true;

    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.on_load(addr, |b| b.read(addr))
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.on_store(addr, v, |b, v| b.write(addr, v))
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        if self.routed(addr) {
            let t = self.t0 + addr.wrapping_sub(self.pc).min(2) as u64;
            self.hit();
            return self.m.read(addr, t, 0);
        }
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        if self.m.layout.inputs.contains(addr) && self.routed(addr) {
            self.m.read_input = true;
        }
        self.on_load(addr, |b| b.load(addr))
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.on_store(addr, v, |b, v| b.store(addr, v))
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.on_load(addr, |b| b.stack_read(addr))
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.on_store(addr, v, |b, v| b.stack_write(addr, v))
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
    fn fetched(&mut self, addr: u16) -> u8 {
        self.inner.fetched(addr)
    }
    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.inner.peek(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.inner.poke(addr, v)
    }

    #[inline]
    fn begin(&mut self, cpu: &Cpu) {
        let op = self.inner.fetched(cpu.pc);
        let tm = &TIMING[op as usize];
        self.tm = tm;
        self.t0 = self.m.time(cpu.cycles);
        (self.t, self.ci, self.k, self.pc, self.inst) = (self.t0, 0, 0, cpu.pc, false);
        self.polled = None;
        self.idx = match tm.index {
            1 => cpu.x,
            2 => cpu.y,
            _ => 0,
        };
        let b1 = self.inner.fetched(cpu.pc.wrapping_add(1)) as u16;
        self.base = match tm.mode {
            ZP..=ZPY | INDX | INDY => b1,
            ABS..=ABSY => b1 | (self.inner.fetched(cpu.pc.wrapping_add(2)) as u16) << 8,
            _ => 0,
        };
        self.settle_quiet();
    }

    fn begin_interrupt(&mut self, cpu: &Cpu) {
        self.tm = &TIMING[0x00];
        self.t0 = self.m.time(cpu.cycles);
        (self.t, self.ci, self.k, self.pc, self.inst) = (self.t0, 0, 0, cpu.pc, false);
        (self.idx, self.base, self.polled) = (0, 0, Some(0));
        self.settle_quiet();
    }

    #[inline(always)]
    fn drives(&self) -> u32 {
        self.m.drives
    }

    fn lines(&mut self, t: u64, which: u32) -> u32 {
        match self.polled.take() {
            Some(v) if which & !LINE_SO != 0 => v & which,
            _ => {
                let t = self.m.time(t);
                self.m.lines(t, which)
            }
        }
    }

    #[inline]
    fn settle(&mut self, n: u32) -> u32 {
        if self.quiet {
            return 0;
        }
        while self.ci < n {
            if !self.writes(self.ci) {
                self.t = self.m.ready(self.t);
            }
            self.t += 1;
            self.ci += 1;
        }
        let stall = (self.t - self.t0).saturating_sub(n as u64);
        if stall > 0 {
            self.unit = true;
            self.m.stolen += stall;
        }
        stall as u32
    }

    fn entry(&mut self, cycles: u64) {
        self.m.enter(cycles);
    }

    fn leave(&mut self, cycles: u64) {
        self.m.leave(cycles, &mut *self.inner);
    }

    fn take_driven(&mut self) -> Vec<(u16, u8, u8)> {
        std::mem::take(&mut self.m.driven)
    }

    #[inline(always)]
    fn mapped(&mut self, addr: u16) -> bool {
        self.routed(addr)
    }

    #[inline(always)]
    fn ranged(&self, addr: u16) -> bool {
        self.m.banked() && self.m.ranged(addr)
    }

    #[inline]
    fn quiet(&mut self, cycles: u64, n: u64) -> bool {
        if self.m.stealers.is_empty() {
            return true;
        }
        let t = self.m.time(cycles);
        self.m.busy(t) >= t.saturating_add(n)
    }

    #[inline(always)]
    fn touched(&mut self) -> bool {
        std::mem::take(&mut self.unit)
    }

    #[inline(always)]
    fn stepped_device(&self) -> bool {
        self.inst
    }

    fn save_devices(&mut self) -> Vec<u8> {
        self.m.save()
    }

    fn load_devices(&mut self, s: &[u8]) {
        self.m.load(s)
    }

    fn device_state(&mut self, out: &mut Vec<u8>) {
        self.m.state(out)
    }

    fn grew(&mut self) -> bool {
        self.m.take_grew()
    }

    fn read_input(&mut self) -> bool {
        std::mem::take(&mut self.m.read_input)
    }

    fn entry_regs(&mut self) -> Option<[u8; 4]> {
        self.m.regs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAY: u16 = 0x1000;

    /// A register reading `$F0` with its last written low nibble.
    #[derive(Clone)]
    struct Latch(u8);

    impl Model for Latch {
        fn read(&mut self, _a: u16, _t: u64, _f: u32) -> u8 {
            0xF0 | self.0
        }
        fn write(&mut self, _a: u16, v: u8, _t: u64, _f: u32) {
            self.0 = v & 0x0F;
        }
        fn canon(&mut self, _p: u32, _t: u64, out: &mut [u8]) {
            out[0] = self.0;
        }
        fn save(&self, out: &mut [u8]) {
            out[0] = self.0;
        }
        fn load(&mut self, s: &[u8]) {
            self.0 = s[0];
        }
    }

    /// RDY low on cycles `start..start + width` of each `frame` while on.
    #[derive(Clone)]
    struct Stealer {
        frame: u64,
        start: u64,
        width: u64,
        on: bool,
    }

    impl Model for Stealer {
        fn read(&mut self, _a: u16, _t: u64, _f: u32) -> u8 {
            self.on as u8
        }
        fn write(&mut self, _a: u16, v: u8, _t: u64, _f: u32) {
            self.on = v & 1 != 0;
        }
        fn ready(&mut self, t: u64) -> u64 {
            let p = t % self.frame;
            if self.on && (self.start..self.start + self.width).contains(&p) {
                return t + self.start + self.width - p;
            }
            t
        }
        fn busy(&mut self, t: u64) -> u64 {
            if !self.on {
                return NEVER;
            }
            let p = t % self.frame;
            if (self.start..self.start + self.width).contains(&p) {
                return t;
            }
            t + (self.start + self.frame - p) % self.frame
        }
        fn steal_bound(&self, n: u64) -> u64 {
            self.width * (n / (self.frame - self.width) + 2)
        }
        fn canon(&mut self, _p: u32, t: u64, out: &mut [u8]) {
            out[0] = self.on as u8;
            out[1..].copy_from_slice(&((t % self.frame) as u16).to_le_bytes());
        }
        fn save(&self, out: &mut [u8]) {
            out[0] = self.on as u8;
        }
        fn load(&mut self, s: &[u8]) {
            self.on = s[0] != 0;
        }
    }

    /// Every access a device sees, `(addr, value, t, write, flags)`.
    #[derive(Clone, Default)]
    struct Log(std::sync::Arc<std::sync::Mutex<Vec<Seen>>>);

    /// `(addr, value, t, write, flags)` of an access.
    type Seen = (u16, u8, u64, bool, u32);

    impl Model for Log {
        fn read(&mut self, a: u16, t: u64, f: u32) -> u8 {
            self.0.lock().unwrap().push((a, 0, t, false, f));
            0x40
        }
        fn write(&mut self, a: u16, v: u8, t: u64, f: u32) {
            self.0.lock().unwrap().push((a, v, t, true, f));
        }
        fn canon(&mut self, _p: u32, _t: u64, _out: &mut [u8]) {}
        fn save(&self, _out: &mut [u8]) {}
        fn load(&mut self, _s: &[u8]) {}
    }

    /// A timer through `0..frame` from the cycle last written; calls enter seven cycles after
    /// the host's `JMP *` in progress when it next wraps ends, with X the phase and C its low
    /// bit; the host counts the calls at `$02`.
    #[derive(Clone)]
    struct Irq {
        frame: u64,
        origin: u64,
    }

    impl Irq {
        fn phase(&self, t: u64) -> u64 {
            (t - self.origin) % self.frame
        }
    }

    impl Model for Irq {
        const SCHEDULES: bool = true;
        fn read(&mut self, _a: u16, t: u64, _f: u32) -> u8 {
            self.phase(t) as u8
        }
        fn write(&mut self, _a: u16, _v: u8, t: u64, _f: u32) {
            self.origin = t;
        }
        fn next_entry(&mut self, t: u64) -> u64 {
            t + (self.frame - self.phase(t)).div_ceil(3) * 3 + 7
        }
        fn leave(&mut self, _t: u64, mem: &Mem) {
            mem.write(2, mem.read(2).wrapping_add(1));
        }
        const REGS: bool = true;
        const WRITES_MEMORY: bool = true;
        fn entry_regs(&mut self, t: u64) -> [u8; 4] {
            let p = self.phase(t);
            [0, p as u8, 0, 0x20 | (p & 1) as u8]
        }
        fn canon(&mut self, _p: u32, t: u64, out: &mut [u8]) {
            out.copy_from_slice(&(self.phase(t) as u16).to_le_bytes());
        }
        fn save(&self, out: &mut [u8]) {
            out.copy_from_slice(&self.origin.to_le_bytes());
        }
        fn load(&mut self, s: &[u8]) {
            self.origin = u64::from_le_bytes(s.try_into().unwrap());
        }
    }

    fn irq(frame: u64) -> Box<Exported> {
        let mut p = part(0xBC04, 0xBC05, 2);
        p.schedules = true;
        export(Irq { frame, origin: 0 }, &[p], 8)
    }

    fn part(lo: u32, hi: u32, canon_len: u32) -> PartSpec {
        PartSpec {
            ranges: vec![(lo, hi)],
            canon_len,
            ..PartSpec::default()
        }
    }

    fn latch() -> Box<Exported> {
        export(Latch(0), &[part(0xB020, 0xB021, 1)], 1)
    }

    fn stealer(frame: u64, start: u64, width: u64) -> Box<Exported> {
        let mut p = part(0xB011, 0xB012, 3);
        p.steals = true;
        let s = Stealer {
            frame,
            start,
            width,
            on: true,
        };
        export(s, &[p], 1)
    }

    fn machine(devs: &[&Exported], period: &[u64]) -> Machine {
        let ptrs: Vec<*const Device> = devs.iter().map(|d| d.device()).collect();
        unsafe { Machine::new(&ptrs, period, 0) }.unwrap()
    }

    fn image(code: &[u8]) -> Box<[u8; 0x10000]> {
        let mut m = Box::new([0u8; 0x10000]);
        m[PLAY as usize..PLAY as usize + code.len()].copy_from_slice(code);
        m
    }

    fn step(code: &[u8], devs: &[&Exported], x: u8, y: u8) -> (u32, Cpu) {
        let (mut ram, mut cpu, mut m) = (image(code), Cpu::new(), machine(devs, &[1000]));
        ram[0x20] = 0xF0;
        ram[0x21] = 0xB0;
        (cpu.pc, cpu.x, cpu.y) = (PLAY, x, y);
        let mut bus = DevBus::new(&mut *ram, &mut m);
        bus.entry(0);
        (cpu.step(&mut bus), cpu)
    }

    fn logged(code: &[u8], x: u8, y: u8) -> Vec<Seen> {
        let log = Log::default();
        let dev = export(log.clone(), &[part(0xB000, 0xB100, 0)], 0);
        step(code, &[&dev], x, y);
        let got = log.0.lock().unwrap().clone();
        got
    }

    /// Holds IRQ low from cycle `due` until its register is read; logs each call's cycle.
    #[derive(Clone)]
    struct Pin {
        due: u64,
        acked: bool,
        calls: std::sync::Arc<std::sync::Mutex<Vec<(char, u64)>>>,
    }

    impl Model for Pin {
        const LINES: u32 = LINE_IRQ | LINE_SO;
        fn lines(&mut self, t: u64) -> u32 {
            self.calls.lock().unwrap().push(('l', t));
            if !self.acked && t >= self.due {
                LINE_IRQ
            } else {
                0
            }
        }
        fn read(&mut self, _a: u16, t: u64, _f: u32) -> u8 {
            self.calls.lock().unwrap().push(('r', t));
            self.acked |= t >= self.due;
            0
        }
        fn write(&mut self, _a: u16, _v: u8, _t: u64, _f: u32) {}
        fn canon(&mut self, _p: u32, _t: u64, out: &mut [u8]) {
            out[0] = self.acked as u8;
        }
        fn save(&self, out: &mut [u8]) {
            out[0] = self.acked as u8;
        }
        fn load(&mut self, s: &[u8]) {
            self.acked = s[0] != 0;
        }
    }

    #[test]
    fn a_device_line_is_polled_before_a_last_cycle_access_and_taken() {
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let pin = Pin {
            due: 2,
            acked: false,
            calls: calls.clone(),
        };
        let dev = export(pin, &[part(0xB030, 0xB031, 1)], 1);
        let mut ram = image(&[0xAD, 0x30, 0xB0, 0xEA]);
        ram[0xFFFE..].copy_from_slice(&[0x00, 0x20]);
        ram[0x2000] = 0xEA;
        let mut m = machine(&[&dev], &[1000]);
        let mut cpu = Cpu::new();
        cpu.pc = PLAY;
        let mut bus = DevBus::new(&mut *ram, &mut m);
        bus.entry(0);
        assert_eq!(bus.drives(), LINE_IRQ | LINE_SO);
        assert_eq!(cpu.step(&mut bus), 4 + 7);
        assert_eq!(cpu.pc, 0x2000);
        assert_eq!(*calls.lock().unwrap(), [('l', 0), ('l', 2), ('r', 3)]);
        cpu.i = 0;
        cpu.step(&mut bus);
        assert_eq!(cpu.pc, 0x2001, "the read acknowledged it");
    }

    /// [`logged`] with the code in a ROM image over RAM holding zeros.
    fn logged_from_rom(code: &[u8], x: u8, y: u8) -> Vec<Seen> {
        let log = Log::default();
        let dev = export(log.clone(), &[part(0xB000, 0xB100, 0)], 0);
        let mem = crate::FlatMemory::new();
        mem.set_ram(0x20, 0xF0);
        mem.set_ram(0x21, 0xB0);
        let mut rom = vec![0u8; 0x1000];
        rom[..code.len()].copy_from_slice(code);
        mem.set_page((PLAY >> 12) as u8, Some(&rom));
        let mut m = machine(&[&dev], &[1000]);
        let mut cpu = Cpu::new();
        (cpu.pc, cpu.x, cpu.y) = (PLAY, x, y);
        let mut hooks = crate::flat::NoHooks;
        let mut flat = mem.bus(&mut hooks);
        let mut bus = DevBus::new(&mut flat, &mut m);
        bus.entry(0);
        cpu.step(&mut bus);
        let got = log.0.lock().unwrap().clone();
        got
    }

    #[test]
    fn code_in_rom_decodes_as_it_runs_not_as_the_ram_beneath() {
        for (code, x, y) in [
            (&[0xAD, 0x12, 0xB0][..], 0, 0),
            (&[0xBD, 0xF0, 0xB0][..], 0x20, 0),
            (&[0x9D, 0x10, 0xB0][..], 0x01, 0),
            (&[0xB1, 0x20][..], 0, 0x30),
            (&[0xFE, 0x10, 0xB0][..], 0x02, 0),
        ] {
            let want = logged(code, x, y);
            assert!(!want.is_empty());
            assert_eq!(logged_from_rom(code, x, y), want, "{code:02X?}");
        }
    }

    #[test]
    fn accesses_fall_on_their_bus_cycles_with_the_dummies() {
        assert_eq!(
            logged(&[0xAD, 0x12, 0xB0], 0, 0),
            [(0xB012, 0, 3, false, 0)]
        );
        let lda_x = logged(&[0xBD, 0xF0, 0xB0], 0x20, 0);
        assert_eq!(
            lda_x,
            [
                (0xB010, 0, 3, false, DUMMY),
                (0xB110 & 0xB0FF, 0, 0, false, 0)
            ][..1]
        );
        assert_eq!(
            logged(&[0xBD, 0x10, 0xB0], 0x01, 0),
            [(0xB011, 0, 3, false, 0)]
        );
        let sta_x = logged(&[0x9D, 0x10, 0xB0], 0x01, 0);
        assert_eq!(
            sta_x,
            [(0xB011, 0, 3, false, DUMMY), (0xB011, 0, 4, true, 0)]
        );
        let inc = logged(&[0xEE, 0x19, 0xB0], 0, 0);
        let rmw = [
            (0xB019, 0, 3, false, 0),
            (0xB019, 0x40, 4, true, DUMMY),
            (0xB019, 0x41, 5, true, 0),
        ];
        assert_eq!(inc, rmw);
        let lda_iy = logged(&[0xB1, 0x20], 0, 0x20);
        assert_eq!(lda_iy, [(0xB010, 0, 4, false, DUMMY)]);
        let lda_zx = logged(&[0xB5, 0x20], 0x01, 0);
        assert!(lda_zx.is_empty());
    }

    #[test]
    fn rdy_stalls_reads_and_lets_writes_through() {
        let s = stealer(1000, 2, 5);
        let (n, cpu) = step(&[0xAD, 0x00, 0x20], &[&s], 0, 0);
        assert_eq!((n, cpu.cycles), (4 + 5, 9));
        let s = stealer(1000, 3, 5);
        let (n, _) = step(&[0x8D, 0x00, 0x20], &[&s], 0, 0);
        assert_eq!(n, 4, "a write cycle goes ahead under RDY");
        let s = stealer(1000, 3, 5);
        let (n, _) = step(&[0x48], &[&s], 0, 0);
        assert_eq!(n, 3);
        let s = stealer(1000, 500, 5);
        assert_eq!(step(&[0xEA], &[&s], 0, 0).0, 2);
    }

    #[test]
    fn the_cap_leaves_room_for_every_stolen_cycle() {
        let s = stealer(1000, 300, 40);
        let m = machine(&[&s], &[1000]);
        let c = m.cap(20_000);
        assert!(c + m.steal_bound(c) <= 20_000 && c + 1 + m.steal_bound(c + 1) > 20_000);
        assert_eq!(machine(&[&latch()], &[1000]).cap(77), 77);
    }

    #[test]
    fn layouts_refuse_overlaps_bad_abis_and_stray_inputs() {
        let (a, b) = (latch(), latch());
        let ptrs = [a.device(), b.device()];
        assert!(unsafe { Machine::new(&ptrs, &[1], 0) }.is_err());
        assert!(unsafe { Machine::new(&ptrs[..1], &[0], 0) }.is_err());
        let mut p = part(0xB000, 0xB001, 1);
        p.inputs = vec![(0xB001, 0xB002)];
        let stray = export(Latch(0), &[p], 1);
        assert!(unsafe { Layout::of(&[stray.device()]) }.is_err());
        let mut bad = export(Latch(0), &[part(0xB000, 0xB001, 1)], 1);
        bad.device.abi = ABI + 1;
        assert!(unsafe { Layout::of(&[bad.device()]) }.is_err());
        bad.device.abi = ABI_MIN;
        assert!(unsafe { Layout::of(&[bad.device()]) }.is_ok());
        bad.device.flags = DRIVES_IRQ;
        assert!(unsafe { Layout::of(&[bad.device()]) }.is_err());
    }

    #[test]
    fn deps_make_parts_relevant_together() {
        let ps = [
            part(0xB000, 0xB001, 1),
            PartSpec {
                deps: 1,
                ..part(0xB001, 0xB002, 1)
            },
        ];
        let dev = export(Latch(3), &ps, 1);
        let mut m = machine(&[&dev], &[100]);
        assert!(m.relevant().is_empty());
        m.read(0xB001, 0, 0);
        assert_eq!(m.relevant(), [(0, 0), (0, 1)]);
        assert!(m.take_grew() && !m.take_grew());
        let mut st = Vec::new();
        m.state(&mut st);
        assert_eq!(st, [3, 3]);
    }

    #[test]
    fn a_device_schedules_the_next_call_by_its_returns_and_gives_its_registers() {
        let q = irq(1000);
        let mut m = machine(&[&q], &[]);
        let mut ram = image(&[]);
        assert_eq!(m.relevant(), [(0, 0)]);
        m.enter(0);
        m.leave(10, &mut *ram);
        assert_eq!((ram[2], m.driven.clone()), (1, vec![(2, 0, 1)]));
        assert_eq!(
            m.driver.iter().copied().collect::<Vec<_>>(),
            [2, 1 << 16 | 2]
        );
        assert_eq!(m.next, 10 + 990 + 7);
        m.enter(0);
        m.leave(4, &mut *ram);
        assert_eq!(m.next, 1011 + 990 + 7);
        m.enter(0);
        assert_eq!(m.regs, Some([0, 8, 0, 0x20]));
        let ptrs = [q.device(), q.device()];
        assert!(unsafe { Machine::new(&ptrs, &[], 0) }.is_err());
        let mut p = part(0xB020, 0xB021, 1);
        p.schedules = true;
        let bad = export(Latch(0), &[p], 1);
        assert!(unsafe { Machine::new(&[bad.device()], &[1000], 0) }.is_err());
        let lat = latch();
        assert!(unsafe { Machine::new(&[lat.device()], &[], 0) }.is_err());
    }
}
