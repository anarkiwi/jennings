//! Two cores on one timeline, each polling and toggling an 8-line port on the shared wires
//! in a tight loop, so the leader's every port access is a sync point; reports combined
//! cycles per second of wall time.
//!
//! `cargo run --release --example bench_system -- [LEADER_CYCLES] [QUANTUM]`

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

fn arg(i: usize, default: u64) -> u64 {
    std::env::args()
        .nth(i)
        .map_or(default, |s| s.parse().expect("a number"))
}

fn main() {
    let cycles = arg(1, 50_000_000);
    let quantum = arg(2, 19_656);
    let template = export(
        Port { wire: None, out: 0 },
        &[PartSpec {
            ranges: vec![(0xDD00, 0xDD01)],
            canon_len: 1,
            ..PartSpec::default()
        }],
        1,
    );
    // loop: LDA $DD00 ; EOR #bit ; STA $DD00 ; JMP loop
    let prog = |bit: u8| {
        [
            0xAD, 0x00, 0xDD, 0x49, bit, 0x8D, 0x00, 0xDD, 0x4C, 0x00, 0x10,
        ]
    };
    let hz = [985_248u64, 1_000_000];
    let mems: Vec<FlatMemory> = (0..2).map(|_| FlatMemory::new()).collect();
    let mut cpus: Vec<Cpu> = (0..2).map(|_| Cpu::new()).collect();
    let mut machines: Vec<Machine> = (0..2)
        // SAFETY: the template outlives the machines.
        .map(|_| unsafe { Machine::new(&[template.device()], &[u64::MAX], 0) }.expect("machine"))
        .collect();
    let wires = Wires::new(&hz).expect("wires");
    for (i, ((mem, cpu), m)) in mems.iter().zip(&mut cpus).zip(&mut machines).enumerate() {
        for (k, &b) in prog(1 << i).iter().enumerate() {
            mem.set_ram(0x1000 + k as u16, b);
        }
        cpu.pc = 0x1000;
        m.enter(0);
        wires.connect(i as u32, m);
    }
    let cores: Vec<Box<dyn Core + '_>> = cpus
        .iter_mut()
        .zip(&mems)
        .zip(machines.iter_mut())
        .enumerate()
        .map(|(i, ((cpu, mem), m))| {
            Box::new(CpuCore {
                cpu,
                mem,
                machine: Some(m),
                hz: hz[i],
                index: i as u32,
            }) as Box<dyn Core>
        })
        .collect();
    let mut sys = System::new(&wires, cores, quantum).expect("system");
    let t0 = Instant::now();
    sys.run(cycles);
    let dt = t0.elapsed().as_secs_f64();
    let total = sys.core(0).cycles() + sys.core(1).cycles();
    println!(
        "{total} combined cycles in {dt:.3} s: {:.2} Mcycles/s combined, {:.1}x real time",
        total as f64 / dt / 1e6,
        sys.core(0).cycles() as f64 / hz[0] as f64 / dt
    );
}
