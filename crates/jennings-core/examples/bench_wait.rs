//! A host handshaking with one drive over the wires, a wait per step: the drive (a 6502 at
//! 2 MHz polling a port) answers each change of the host's line 0 on its line 1, and the
//! host waits for each answer with `System::run_until`. A parked clock core sets the tick
//! rate as a second core. Reports the cost of a wait above the drive cycles it runs.
//!
//! `cargo run --release --example bench_wait -- [WAITS] [DRIVE_CYCLES]`

use std::time::Instant;

use jennings_core::device::{export, Model, PartSpec};
use jennings_core::{Core, Cpu, CpuCore, FlatMemory, Machine, System, Wire, Wires};

#[derive(Clone)]
struct Port {
    wire: Option<Wire>,
    out: u8,
}

impl Model for Port {
    const WIRES: bool = true;
    fn attach(&mut self, wire: Option<Wire>) {
        self.wire = wire;
    }
    fn read(&mut self, _a: u16, t: u64, _f: u32) -> u8 {
        self.wire.map_or(0xFF, |w| {
            (0..8).fold(0, |v, i| v | (w.level(i, t) as u8) << i)
        })
    }
    fn write(&mut self, _a: u16, v: u8, t: u64, _f: u32) {
        self.out = v;
        if let Some(w) = self.wire {
            (0..8).for_each(|i| w.drive(i, v >> i & 1 != 0, t));
        }
    }
    fn canon(&mut self, _p: u32, _t: u64, out: &mut [u8]) {
        out[0] = self.out;
    }
    fn save(&self, out: &mut [u8]) {
        out[0] = self.out;
    }
    fn load(&mut self, s: &[u8]) {
        self.out = s[0];
    }
}

/// A core parked past any time the drive reaches, setting the wires' tick only.
struct Clock(u64);

impl Core for Clock {
    fn hz(&self) -> u64 {
        self.0
    }
    fn cycles(&self) -> u64 {
        u64::MAX / 4
    }
    fn run(&mut self, _until: u64, _wires: &Wires) -> u64 {
        self.cycles()
    }
    fn save(&mut self, _out: &mut Vec<u8>) {}
    fn load(&mut self, _state: &[u8]) -> Result<(), &'static str> {
        Ok(())
    }
}

fn arg(i: usize, default: u64) -> u64 {
    std::env::args()
        .nth(i)
        .map_or(default, |s| s.parse().expect("a number"))
}

const DRIVE_HZ: u64 = 2_000_000;
const HOST_HZ: u64 = 985_248;

/// Run `f` over a fresh drive and host on their wires.
fn with_system<R>(f: impl FnOnce(&Wires, u32, &mut System) -> R) -> R {
    let template = export(
        Port { wire: None, out: 0 },
        &[PartSpec {
            ranges: vec![(0x1800, 0x1801)],
            canon_len: 1,
            ..PartSpec::default()
        }],
        1,
    );
    // loop: LDA $1800 ; ASL A ; AND #2 ; STA $1800 ; JMP loop: line 1 low while 0 is high.
    let prog = [
        0xAD, 0x00, 0x18, 0x0A, 0x29, 0x02, 0x8D, 0x00, 0x18, 0x4C, 0x00, 0x10,
    ];
    let mem = FlatMemory::new();
    let mut cpu = Cpu::new();
    // SAFETY: the template outlives the machine.
    let mut m = unsafe { Machine::new(&[template.device()], &[u64::MAX], 0) }.expect("machine");
    let wires = Wires::new(&[DRIVE_HZ, HOST_HZ]).expect("wires");
    wires.set_history(1 << 20);
    let host = wires.add_source();
    for (k, &b) in prog.iter().enumerate() {
        mem.set_ram(0x1000 + k as u16, b);
    }
    cpu.pc = 0x1000;
    m.enter(0);
    wires.connect(0, &mut m);
    let cores: Vec<Box<dyn Core + '_>> = vec![
        Box::new(CpuCore {
            cpu: &mut cpu,
            mem: &mem,
            machine: Some(&mut m),
            hz: DRIVE_HZ,
            index: 0,
        }),
        Box::new(Clock(HOST_HZ)),
    ];
    let mut sys = System::new(&wires, cores, 19_656).expect("system");
    f(&wires, host, &mut sys)
}

fn main() {
    let waits = arg(1, 2_000_000);
    let plain = arg(2, 100_000_000);
    let (cycles, dt) = with_system(|_, _, sys| {
        let t0 = Instant::now();
        sys.run(plain);
        (sys.core(0).cycles(), t0.elapsed().as_secs_f64())
    });
    let rate = cycles as f64 / dt;
    let (cycles, dt, met) = with_system(|w, host, sys| {
        let per_cycle = w.ticks_per_cycle(0);
        let mut low = false;
        let mut met = 0u64;
        let t0 = Instant::now();
        for _ in 0..waits {
            low = !low;
            w.drive_source(host, 0, low, sys.now()).expect("host");
            if sys
                .run_until(1 << 1, sys.now() + 1000 * per_cycle)
                .is_some()
            {
                met += 1;
            }
        }
        (sys.core(0).cycles(), t0.elapsed().as_secs_f64(), met)
    });
    let per_wait = dt / waits as f64;
    let cycles_per_wait = cycles as f64 / waits as f64;
    let overhead = per_wait - cycles_per_wait / rate;
    println!(
        "drive alone {:.2} Mcycles/s; {waits} waits ({met} met), {cycles_per_wait:.1} drive \
         cycles each: {:.2} Mcycles/s, {:.3} us a wait, {:.3} us above its cycles",
        rate / 1e6,
        cycles as f64 / dt / 1e6,
        per_wait * 1e6,
        overhead * 1e6
    );
}
