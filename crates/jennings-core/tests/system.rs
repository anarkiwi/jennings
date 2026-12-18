use jennings_core::{Core, Cpu, CpuCore, FlatMemory, System, Wires};

#[test]
fn wires_need_clocks_that_fit() {
    assert!(Wires::new(&[]).is_err());
    assert!(Wires::new(&[1_000_000, 0]).is_err());
    assert!(Wires::new(&[u64::MAX, u64::MAX - 1]).is_err());
    let w = Wires::new(&[985_248, 1_000_000]).expect("wires");
    assert_eq!(w.lcm, 30_789_000_000);
    assert_eq!(
        (w.ticks_per_cycle(0), w.ticks_per_cycle(1)),
        (31_250, 30_789)
    );
}

#[test]
fn lines_are_the_wired_and_of_each_cores_drives_in_time() {
    let w = Wires::new(&[1, 2]).expect("wires");
    w.drive(1, 3, true, 10);
    w.drive(0, 3, true, 30);
    w.drive(1, 3, false, 20);
    assert!(w.level(0, 3, 4) && !w.level(0, 3, 5) && w.level(0, 3, 10));
    assert!(!w.level(1, 3, 15) && !w.level(0, 3, 30) && w.level(1, 3, 59));
    assert!(w.level(0, 40, 0));
    w.drive(0, 40, true, 50);
    assert_eq!(w.low_at(59), 0);
    assert_eq!(w.low_at(1000), 1 << 3);
}

fn nop_core<'a>(cpu: &'a mut Cpu, mem: &'a FlatMemory, hz: u64, i: u32) -> Box<dyn Core + 'a> {
    Box::new(CpuCore {
        cpu,
        mem,
        machine: None,
        hz,
        index: i,
    })
}

#[test]
fn a_system_runs_every_core_to_the_leaders_tick_and_saves() {
    let (m0, m1) = (FlatMemory::new(), FlatMemory::new());
    let (mut c0, mut c1) = (Cpu::new(), Cpu::new());
    c0.pc = 0x1000;
    c1.pc = 0x1000;
    let w = Wires::new(&[2, 3]).expect("wires");
    let cores = vec![nop_core(&mut c0, &m0, 2, 0), nop_core(&mut c1, &m1, 3, 1)];
    assert!(System::new(&w, Vec::new(), 1).is_err());
    let mut s = System::new(&w, cores, 7).expect("system");
    s.run(100);
    let (lead, lag) = (s.core(0).cycles(), s.core(1).cycles());
    assert!(lead >= 100 && lag * 2 >= lead * 3 && (lag - 7) * 2 < lead * 3);
    let saved = s.save();
    s.run(50);
    s.load(&saved).expect("load");
    assert_eq!(s.core(0).cycles(), lead);
    assert!(s.load(&saved[..saved.len() - 1]).is_err());
    assert!(s.load(&[9, 0, 0, 0]).is_err());
    let mut other = saved.clone();
    other[4] = 5;
    assert!(s.load(&other).is_err());
}

#[test]
fn a_system_checks_its_quantum_and_clocks() {
    let m = FlatMemory::new();
    let mut c = Cpu::new();
    let w = Wires::new(&[2]).expect("wires");
    assert!(System::new(&w, vec![nop_core(&mut c, &m, 2, 0)], 0).is_err());
    let mut c = Cpu::new();
    assert!(System::new(&w, vec![nop_core(&mut c, &m, 3, 0)], 1).is_err());
}

#[test]
fn a_clock_changes_on_an_exact_cycle_and_ticks_stay_continuous() {
    assert!(Wires::with_clocks(&[&[]]).is_err());
    let w = Wires::with_clocks(&[&[2], &[1, 2]]).expect("wires");
    assert_eq!((w.lcm, w.hz(1), w.tick_of(1, 3)), (2, 1, 6));
    assert!(w.set_clock(1, 3, 5).is_err());
    assert!(w.set_clock(4, 1, 5).is_err());
    w.set_clock(1, 2, 4).expect("a change ahead");
    assert_eq!(
        (w.tick_of(1, 3), w.tick_of(1, 4), w.tick_of(1, 6)),
        (6, 8, 10)
    );
    w.set_clock(1, 2, 2).expect("an earlier change replaces it");
    assert_eq!((w.tick_of(1, 2), w.tick_of(1, 6)), (4, 8));
    w.set_clock(1, 1, 0).expect("a change on the first cycle");
    assert_eq!((w.tick_of(1, 6), w.hz(1)), (12, 1));
    assert!(w.started(1, 5));
    assert!(w.set_clock(1, 2, 4).is_err());
}

#[test]
fn a_lagger_catching_up_after_a_slowdown_stops_at_the_leaders_tick() {
    let (m0, m1) = (FlatMemory::new(), FlatMemory::new());
    let (mut c0, mut c1) = (Cpu::new(), Cpu::new());
    let w = Wires::with_clocks(&[&[1], &[1, 4]]).expect("wires");
    w.set_clock(1, 4, 0).expect("fast");
    w.set_clock(1, 1, 30).expect("then slow");
    let cores = vec![nop_core(&mut c0, &m0, 1, 0), nop_core(&mut c1, &m1, 4, 1)];
    let mut s = System::new(&w, cores, 1000).expect("system");
    s.run(20);
    let (lead, lag) = (s.core(0).cycles(), s.core(1).cycles());
    assert!(w.tick_of(1, lag) >= w.tick_of(0, lead));
    assert!(w.tick_of(1, lag - 7) < w.tick_of(0, lead));
    let saved = s.save();
    s.run(50);
    s.load(&saved).expect("load");
    assert_eq!((s.core(1).cycles(), w.hz(1)), (lag, 1));
}
