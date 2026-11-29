//! Check [`mask_orbit`] of `PC` on 64 KiB images against [`orbit`] (with `brute`) or
//! [`memo_orbit`] (with `memo`):
//! `$D000-$DFFF` volatile and the rest the state: the accesses and edges must be the same,
//! and the calls to the first repeat are printed beside; prints the groups, the counts and
//! the seconds each took.
//!
//! `cargo run --release --example mask -- PC LIMIT [brute|memo|none] IMAGE...`

use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

use jennings_core::{mask_orbit, memo_orbit, orbit, AddrSet, Cpu, Grain, REG};

fn digest(_: &Cpu, ram: &mut [u8; 0x10000]) -> u128 {
    let (mut lo, mut hi) = (DefaultHasher::new(), DefaultHasher::new());
    (&ram[..0xD000], &ram[0xE000..]).hash(&mut lo);
    (&ram[0xE000..], 1u8, &ram[..0xD000]).hash(&mut hi);
    (hi.finish() as u128) << 64 | lo.finish() as u128
}

fn name(loc: u32) -> String {
    if loc >= REG {
        format!("r{}", loc - REG)
    } else {
        format!("${loc:04X}")
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pc = u16::from_str_radix(args[1].trim_start_matches("0x"), 16).expect("PC in hex");
    let limit: usize = args[2].parse().expect("LIMIT");
    let against = args[3].as_str();
    let (mut volatile, mut keep) = (AddrSet::default(), AddrSet::default());
    volatile.insert_range(0xD000, 0xE000);
    keep.insert_range(0, 0xD000);
    keep.insert_range(0xE000, 0x10000);
    let mut ok = true;
    for path in &args[4..] {
        let data = std::fs::read(path).expect("read IMAGE");
        let label = path.rsplit('/').next().unwrap_or(path);
        let fresh = || {
            let mut ram = Box::new([0u8; 0x10000]);
            ram.copy_from_slice(&data);
            (ram, Cpu::new(), Instant::now())
        };
        let (mut ram, mut cpu, t0) = fresh();
        let (got, stats) = mask_orbit(
            &mut cpu,
            &mut *ram,
            pc,
            0,
            10_000_000,
            limit,
            &volatile,
            &keep,
            || false,
        );
        let secs = t0.elapsed().as_secs_f64();
        for g in &stats.groups {
            if g.cells.len() == 1 && g.alone <= 2 && !g.sink {
                continue;
            }
            let cells: Vec<String> = g.cells.iter().take(6).map(|&l| name(l)).collect();
            let more = g.cells.len().saturating_sub(6);
            println!(
                "  group of {:3} [{}{}]: {} alone, {} with; read by {}{}",
                g.cells.len(),
                cells.join(" "),
                if more > 0 {
                    format!(" +{more}")
                } else {
                    String::new()
                },
                g.alone,
                g.with,
                g.read_by,
                if g.sink {
                    format!(
                        "; sink: {} states, tail {} period {}",
                        g.states, g.tail, g.period
                    )
                } else {
                    String::new()
                },
            );
        }
        println!(
            "{label} {:?} repeat {:?} accesses {} edges {} seconds {secs:.3}",
            got.end,
            stats.whole,
            got.accesses.len(),
            got.edges.len()
        );
        let mut s = stats.clone();
        s.groups.clear();
        println!("  {s:?}");
        if against == "brute" || against == "memo" {
            let (mut ram, mut cpu, t0) = fresh();
            let o = if against == "brute" {
                orbit(
                    &mut cpu,
                    &mut *ram,
                    pc,
                    0,
                    10_000_000,
                    limit,
                    None,
                    &volatile,
                    digest,
                    || false,
                )
            } else {
                let (o, _) = memo_orbit(
                    &mut cpu,
                    &mut *ram,
                    pc,
                    0,
                    10_000_000,
                    limit,
                    None,
                    &volatile,
                    &keep,
                    &[],
                    Grain::Split,
                    || false,
                );
                o
            };
            let same = o.accesses == got.accesses && o.edges == got.edges;
            ok &= same;
            println!(
                "  {against} {:?} states {} accesses {} edges {} seconds {:.3} same {same}",
                o.end,
                o.states,
                o.accesses.len(),
                o.edges.len(),
                t0.elapsed().as_secs_f64()
            );
            if !same {
                let miss =
                    |a: &[u64], b: &[u64]| a.iter().filter(|k| b.binary_search(k).is_err()).count();
                println!(
                    "  accesses missing {} extra {}; edges missing {} extra {}",
                    miss(&o.accesses, &got.accesses),
                    miss(&got.accesses, &o.accesses),
                    miss(&o.edges, &got.edges),
                    miss(&got.edges, &o.edges)
                );
            }
        }
    }
    std::process::exit(if ok { 0 } else { 1 });
}
