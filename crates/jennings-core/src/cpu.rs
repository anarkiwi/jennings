//! 6510 register file, interrupts and the control-flow resolvers.

use crate::bus::Bus;
use crate::cpu_gen;

pub const NMI: u16 = 0xFFFA;
pub const RESET: u16 = 0xFFFC;
pub const IRQ: u16 = 0xFFFE;

/// The length of [`Cpu::save_state`].
pub const CPU_STATE: usize = 38;

/// The length of [`Cpu::save_lines`].
pub const LINES_STATE: usize = 25;

/// A line bit as [`Bus::lines`] reports it: IRQ held low (a level).
pub const LINE_IRQ: u32 = 1;
/// A line bit as [`Bus::lines`] reports it: NMI held low (a level; the CPU takes its edges).
pub const LINE_NMI: u32 = 2;
/// A line bit as [`Bus::lines`] reports it: a falling edge on SO since last asked.
pub const LINE_SO: u32 = 4;

/// The ANE/LXA constant most NMOS 6510s show.
pub const MAGIC: u8 = 0xEE;

const NEVER: u64 = u64::MAX;

/// The CPU's interrupt and SO inputs as the host drives them.
///
/// `irq` is the wired-OR of up to 32 sources; it has held since cycle `irq_at`, and before
/// that the line was `irq_was`. `nmi_edge` is the cycle of an NMI falling edge the CPU has
/// not yet taken. `dev_nmi` is the devices' NMI level at the last poll.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lines {
    pub irq: u32,
    pub irq_at: u64,
    pub irq_was: bool,
    pub nmi: bool,
    pub nmi_edge: u64,
    pub dev_nmi: bool,
    /// Whether an instruction must poll: IRQ is low or changing, or an NMI edge waits.
    pub live: bool,
}

impl Default for Lines {
    fn default() -> Self {
        Lines {
            irq: 0,
            irq_at: 0,
            irq_was: false,
            nmi: false,
            nmi_edge: NEVER,
            dev_nmi: false,
            live: false,
        }
    }
}

impl Lines {
    /// Whether the host's IRQ line is low on cycle `t`.
    #[inline(always)]
    pub fn irq_on(&self, t: u64) -> bool {
        if t >= self.irq_at {
            self.irq != 0
        } else {
            self.irq_was
        }
    }

    /// Recompute [`Lines::live`].
    #[inline(always)]
    pub fn relive(&mut self) {
        self.live = self.irq != 0 || self.irq_was || self.nmi_edge != NEVER;
    }

    /// Hold (`on`) or release IRQ for the sources in `src` from cycle `at`.
    pub fn set_irq(&mut self, src: u32, on: bool, at: u64) {
        let was = self.irq != 0;
        if on {
            self.irq |= src;
        } else {
            self.irq &= !src;
        }
        if (self.irq != 0) != was {
            (self.irq_was, self.irq_at) = (was, at);
        }
        self.relive();
    }

    /// Hold or release NMI from cycle `at`; a falling edge waits to be taken.
    pub fn set_nmi(&mut self, on: bool, at: u64) {
        if on && !self.nmi && self.nmi_edge == NEVER {
            self.nmi_edge = at;
        }
        self.nmi = on;
        self.relive();
    }
}

/// A change to the [`Lines`] a host asks for while the CPU runs, applied by [`Bus::host_lines`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineOp {
    /// [`Lines::set_irq`] of the sources, the level and the cycle.
    Irq(u32, bool, u64),
    /// [`Lines::set_nmi`] of the level and the cycle.
    Nmi(bool, u64),
    /// An SO edge: V is set.
    So,
}

/// Register file as `PcodeVM.reg`: A/X/Y/SP and one byte (0/1) per flag.
///
/// `d` selects the NMOS decimal results of ADC, SBC and ARR. `cycles` is
/// the running count (`processorCycles`); `jams` counts executed JAMs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cpu {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub c: u8,
    pub z: u8,
    pub i: u8,
    pub d: u8,
    pub b: u8,
    pub v: u8,
    pub n: u8,
    pub pc: u16,
    pub cycles: u64,
    pub jammed: bool,
    pub jams: u64,
    /// Instructions executed since `new`/`reset` (interrupts are not instructions).
    pub steps: u64,
    /// The opcode of the instruction executing, or last executed (`$00`, BRK's, through an
    /// interrupt sequence).
    pub op: u8,
    /// The constant ANE and LXA OR into A: [`MAGIC`] on most chips, `$FF` or `$00` on others.
    pub magic: u8,
    /// Whether a JAM halts the CPU, PC left on it and no interrupt taken until reset, instead
    /// of skipping a byte.
    pub jam_halts: bool,
    /// The PC of the last JAM executed since `new`/`reset`.
    pub jam_pc: Option<u16>,
    /// I before the CLI, SEI or PLP executing, which polls with it.
    pub i_was: u8,
    /// The interrupt lines as the host drives them.
    pub lines: Lines,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

/// 1 if `base + idx` leaves `base`'s page.
#[inline(always)]
pub(crate) fn cross(base: u32, idx: u8) -> u32 {
    ((base & 0xFF00) != ((base + idx as u32) & 0xFF00)) as u32
}

impl Cpu {
    /// The registers, flags and counters as bytes, for [`load_state`](Self::load_state).
    pub fn save_state(&self) -> Vec<u8> {
        let mut out = vec![
            self.a,
            self.x,
            self.y,
            self.sp,
            self.c,
            self.z,
            self.i,
            self.d,
            self.b,
            self.v,
            self.n,
            self.jammed as u8,
        ];
        out.extend(self.pc.to_le_bytes());
        for v in [self.cycles, self.jams, self.steps] {
            out.extend(v.to_le_bytes());
        }
        out
    }

    /// Restore a [`save_state`](Self::save_state); errs on one of another length.
    pub fn load_state(&mut self, state: &[u8]) -> Result<(), &'static str> {
        if state.len() != CPU_STATE {
            return Err("a CPU state of another length");
        }
        let r = &state[..12];
        [self.a, self.x, self.y, self.sp, self.c, self.z] = [r[0], r[1], r[2], r[3], r[4], r[5]];
        [self.i, self.d, self.b, self.v, self.n] = [r[6], r[7], r[8], r[9], r[10]];
        self.jammed = r[11] != 0;
        self.pc = u16::from_le_bytes([state[12], state[13]]);
        let word = |i: usize| u64::from_le_bytes(state[14 + 8 * i..22 + 8 * i].try_into().unwrap());
        (self.cycles, self.jams, self.steps) = (word(0), word(1), word(2));
        Ok(())
    }

    pub fn new() -> Self {
        Cpu {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFF,
            c: 0,
            z: 0,
            i: 0,
            d: 0,
            b: 0,
            v: 0,
            n: 0,
            pc: 0,
            cycles: 0,
            jammed: false,
            jams: 0,
            steps: 0,
            op: 0,
            magic: MAGIC,
            jam_halts: false,
            jam_pc: None,
            i_was: 0,
            lines: Lines::default(),
        }
    }

    /// The state [`Cpu::save_state`] leaves out, for [`load_lines`](Self::load_lines): the
    /// lines, the opcode, the ANE/LXA constant, JAM halting and the JAM PC.
    pub fn save_lines(&self) -> Vec<u8> {
        let l = &self.lines;
        let mut out = Vec::with_capacity(LINES_STATE);
        out.extend(l.irq.to_le_bytes());
        out.extend(l.irq_at.to_le_bytes());
        out.extend(l.nmi_edge.to_le_bytes());
        let flags = l.irq_was as u8 | (l.nmi as u8) << 1 | (l.dev_nmi as u8) << 2;
        let flags = flags | (self.jam_halts as u8) << 3 | (self.jam_pc.is_some() as u8) << 4;
        out.extend([flags, self.op, self.magic]);
        out.extend(self.jam_pc.unwrap_or(0).to_le_bytes());
        out
    }

    /// Restore a [`save_lines`](Self::save_lines); errs on one of another length.
    pub fn load_lines(&mut self, state: &[u8]) -> Result<(), &'static str> {
        if state.len() != LINES_STATE {
            return Err("a lines state of another length");
        }
        let word = |i: usize| u64::from_le_bytes(state[i..i + 8].try_into().unwrap());
        let flags = state[20];
        self.lines = Lines {
            irq: u32::from_le_bytes(state[..4].try_into().unwrap()),
            irq_at: word(4),
            irq_was: flags & 1 != 0,
            nmi: flags & 2 != 0,
            nmi_edge: word(12),
            dev_nmi: flags & 4 != 0,
            live: false,
        };
        self.lines.relive();
        self.jam_halts = flags & 8 != 0;
        self.jam_pc = (flags & 16 != 0).then(|| u16::from_le_bytes([state[23], state[24]]));
        (self.op, self.magic) = (state[21], state[22]);
        Ok(())
    }

    /// `NV-BDIZC` with B and the unused bit set, as py65's `MPU.p` reads.
    pub fn p(&self) -> u8 {
        self.status(1)
    }

    /// Set C/Z/I/D/V/N from `p`; B and bit 5 are not stored.
    pub fn set_p(&mut self, p: u8) {
        self.c = p & 1;
        self.z = (p >> 1) & 1;
        self.i = (p >> 2) & 1;
        self.d = (p >> 3) & 1;
        self.v = (p >> 6) & 1;
        self.n = (p >> 7) & 1;
    }

    /// Take A, X, Y and P from `regs` where given.
    #[inline]
    pub fn take_regs(&mut self, regs: Option<[u8; 4]>) {
        if let Some([a, x, y, p]) = regs {
            (self.a, self.x, self.y) = (a, x, y);
            self.set_p(p);
        }
    }

    #[inline(always)]
    fn status(&self, brk: u8) -> u8 {
        self.c
            | (self.z << 1)
            | (self.i << 2)
            | (self.d << 3)
            | (self.v << 6)
            | (self.n << 7)
            | 0x20
            | (brk << 4)
    }

    /// Clear registers and flags, SP=$FF, zero the cycle count; PC from `pc` or the reset vector.
    /// The ANE/LXA constant, JAM halting and the levels the host holds the lines at are kept;
    /// an NMI edge not yet taken is dropped.
    pub fn reset<B: Bus>(&mut self, bus: &mut B, pc: Option<u16>) {
        let (magic, jam_halts) = (self.magic, self.jam_halts);
        let mut lines = Lines {
            irq_at: 0,
            irq_was: false,
            nmi_edge: NEVER,
            ..self.lines.clone()
        };
        lines.relive();
        *self = Cpu::new();
        (self.magic, self.jam_halts, self.lines) = (magic, jam_halts, lines);
        self.pc = pc.unwrap_or_else(|| Self::vector(bus, RESET));
    }

    /// Whether a JAM has halted the CPU.
    #[inline(always)]
    pub fn halted(&self) -> bool {
        self.jammed && self.jam_halts
    }

    /// An SO falling edge: V is set.
    pub fn so(&mut self) {
        self.v = 1;
    }

    /// Execute one instruction; cycles taken, page-cross and branch extras included.
    ///
    /// SO edges a device reports up to the instruction's first cycle set V before it, later
    /// ones after it. Where the IRQ or NMI line calls for it at the instruction's poll point,
    /// the interrupt sequence follows it in the same step, and its cycles are added.
    #[inline]
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        if B::DEVICES {
            let t0 = self.cycles;
            if bus.drives() & LINE_SO != 0 && bus.lines(t0, LINE_SO) & LINE_SO != 0 {
                self.v = 1;
            }
            bus.begin(self);
        }
        let own = cpu_gen::execute(self, bus);
        let mut n = own;
        if B::DEVICES {
            n += bus.settle(n);
        }
        self.cycles += n as u64;
        self.steps += 1;
        if B::HOST_LINES {
            bus.host_lines(self);
        }
        if self.lines.live || (B::DEVICES && bus.drives() != 0) {
            n += self.poll(bus, own, n);
        }
        n
    }

    /// The cycle on which the instruction of `own` cycles started at `t0` polls the interrupt
    /// lines, `n` its cycles with those stolen: the start of its last, except a taken branch
    /// that stays in its page polls before its operand.
    #[inline(always)]
    fn poll_cycle(&self, t0: u64, own: u32, n: u32) -> u64 {
        if self.op & 0x1F == 0x10 && own == 3 {
            return t0;
        }
        t0 + n.saturating_sub(2) as u64
    }

    /// Take NMI or IRQ as the lines stand at the poll point of the instruction just run, of
    /// `own` cycles and `n` with those stolen; cycles taken.
    #[inline(never)]
    fn poll<B: Bus>(&mut self, bus: &mut B, own: u32, n: u32) -> u32 {
        if self.halted() {
            return 0;
        }
        let p = self.poll_cycle(self.cycles - n as u64, own, n);
        let dev = if B::DEVICES && bus.drives() != 0 {
            bus.lines(p, LINE_IRQ | LINE_NMI | LINE_SO)
        } else {
            0
        };
        if dev & LINE_SO != 0 {
            self.v = 1;
        }
        let dev_nmi = dev & LINE_NMI != 0;
        if dev_nmi && !self.lines.dev_nmi && self.lines.nmi_edge == NEVER {
            self.lines.nmi_edge = p;
        }
        self.lines.dev_nmi = dev_nmi;
        if p >= self.lines.irq_at {
            self.lines.irq_was = self.lines.irq != 0;
        }
        self.lines.relive();
        if self.lines.nmi_edge <= p {
            self.lines.nmi_edge = NEVER;
            self.lines.relive();
            return self.interrupt(bus, NMI);
        }
        let i = match self.op {
            0x28 | 0x58 | 0x78 => self.i_was,
            _ => self.i,
        };
        if i == 0 && (self.lines.irq_on(p) || dev & LINE_IRQ != 0) {
            return self.interrupt(bus, IRQ);
        }
        0
    }

    /// Take a maskable interrupt unless I is set; cycles taken (0 if masked or halted).
    pub fn irq<B: Bus>(&mut self, bus: &mut B) -> u32 {
        if self.i != 0 || self.halted() {
            return 0;
        }
        self.interrupt(bus, IRQ)
    }

    /// Take a non-maskable interrupt; cycles taken (0 if halted).
    pub fn nmi<B: Bus>(&mut self, bus: &mut B) -> u32 {
        if self.halted() {
            return 0;
        }
        self.interrupt(bus, NMI)
    }

    fn interrupt<B: Bus>(&mut self, bus: &mut B, vec: u16) -> u32 {
        self.op = 0x00;
        if B::DEVICES {
            bus.begin_interrupt(self);
        }
        bus.sync(self);
        let sp = Self::push(bus, self.sp, (self.pc >> 8) as u8);
        let sp = Self::push(bus, sp, self.pc as u8);
        let sp = Self::push(bus, sp, self.status(0));
        let pc = Self::vector(bus, vec);
        self.sp = sp;
        self.i = 1;
        self.pc = pc;
        let mut n = 7;
        if B::DEVICES {
            n += bus.settle(n);
        }
        self.cycles += n as u64;
        n
    }

    #[inline(always)]
    fn vector<B: Bus>(bus: &mut B, addr: u16) -> u16 {
        let lo = bus.read(addr) as u16;
        lo | ((bus.read(addr.wrapping_add(1)) as u16) << 8)
    }

    /// Push `v` with SP at `sp`; the new SP.
    #[inline(always)]
    fn push<B: Bus>(bus: &mut B, sp: u8, v: u8) -> u8 {
        bus.write(0x100 | sp as u16, v);
        sp.wrapping_sub(1)
    }

    /// Pull with SP at `sp`; the new SP and the byte.
    #[inline(always)]
    fn pull<B: Bus>(bus: &mut B, sp: u8) -> (u8, u8) {
        let sp = sp.wrapping_add(1);
        (sp, bus.read(0x100 | sp as u16))
    }

    /// Resolve a relative branch at `pc`; extra cycles (taken +1, page cross +1).
    #[inline(always)]
    pub(crate) fn branch(&mut self, taken: bool, pc: u16, off: u32) -> u32 {
        let ft = pc.wrapping_add(2);
        if !taken {
            self.pc = ft;
            return 0;
        }
        let tgt = ft.wrapping_add(off as u8 as i8 as u16);
        self.pc = tgt;
        1 + ((ft ^ tgt) & 0xFF00 != 0) as u32
    }

    // The control resolvers read `self` and return the new SP and PC (plus P for
    // `rti`) for the caller to commit after their bus accesses (see `Bus::sync`).

    #[inline(always)]
    pub(crate) fn jsr<B: Bus>(&self, bus: &mut B, ret: u16, tgt: u16) -> (u8, u16) {
        let sp = Self::push(bus, self.sp, (ret >> 8) as u8);
        (Self::push(bus, sp, ret as u8), tgt)
    }

    #[inline(always)]
    pub(crate) fn rts<B: Bus>(&self, bus: &mut B) -> (u8, u16) {
        let (sp, lo) = Self::pull(bus, self.sp);
        let (sp, hi) = Self::pull(bus, sp);
        (sp, ((hi as u16) << 8 | lo as u16).wrapping_add(1))
    }

    #[inline(always)]
    pub(crate) fn rti<B: Bus>(&self, bus: &mut B) -> (u8, u16, u8) {
        let (sp, p) = Self::pull(bus, self.sp);
        let (sp, lo) = Self::pull(bus, sp);
        let (sp, hi) = Self::pull(bus, sp);
        (sp, (hi as u16) << 8 | lo as u16, p)
    }

    /// `BRK`: push `ret` and P (B set); the new SP and the IRQ vector. The caller sets I.
    #[inline(always)]
    pub(crate) fn brk<B: Bus>(&self, bus: &mut B, ret: u16) -> (u8, u16) {
        let sp = Self::push(bus, self.sp, (ret >> 8) as u8);
        let sp = Self::push(bus, sp, ret as u8);
        let sp = Self::push(bus, sp, self.status(1));
        (sp, Self::vector(bus, IRQ))
    }

    /// `JMP (ptr)` with the NMOS page-wrap of the pointer's high byte.
    #[inline(always)]
    pub(crate) fn jmp_ind<B: Bus>(bus: &mut B, ptr: u16) -> u16 {
        let lo = bus.read(ptr) as u16;
        let hi = bus.read((ptr & 0xFF00) | (ptr.wrapping_add(1) & 0xFF)) as u16;
        (hi << 8) | lo
    }

    /// JAM/KIL: flag the lock-up and record its PC; skip a byte so drivers do not hang, or
    /// with [`jam_halts`](Self::jam_halts) stay on it.
    #[inline(always)]
    pub(crate) fn jam(&mut self, pc: u16) {
        self.jammed = true;
        self.jams += 1;
        self.jam_pc = Some(pc);
        self.pc = if self.jam_halts {
            pc
        } else {
            pc.wrapping_add(1)
        };
    }
}
