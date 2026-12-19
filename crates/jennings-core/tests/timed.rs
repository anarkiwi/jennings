use jennings_core::{Core, Cpu, CpuCore, FlatMemory, System, Wire, Wires};

fn nop_core<'a>(cpu: &'a mut Cpu, mem: &'a FlatMemory, hz: u64, i: u32) -> Box<dyn Core + 'a> {
    Box::new(CpuCore {
        cpu,
        mem,
        machine: None,
        hz,
        index: i,
    })
}

fn wire(w: &Wires, core: u32) -> Wire {
    Wire { w: w.abi(), core }
}

#[test]
fn a_release_reads_low_for_its_lines_or_its_sources_rise_time() {
    let w = Wires::new(&[1]).expect("wires");
    let host = w.add_source();
    assert_eq!((host, w.sources()), (1, 2));
    w.set_rise(0, 4).expect("rise");
    assert!(w.set_rise(32, 1).is_err());
    w.drive_source(host, 0, true, 10).expect("drive");
    w.drive_source(host, 0, false, 20).expect("drive");
    w.drive_source(host, 1, true, 10).expect("drive");
    w.drive_source(host, 1, false, 20).expect("drive");
    let low: Vec<u32> = [9, 10, 20, 23, 24].iter().map(|&t| w.low_at(t)).collect();
    assert_eq!(low, [0, 3, 1, 1, 0]);
    w.set_rise_for(host, 1, Some(2)).expect("own rise");
    assert_eq!((w.low_at(21), w.low_at(22)), (3, 1));
    w.set_rise_for(host, 1, None).expect("the line's again");
    assert_eq!(w.low_at(21), 1);
    assert!(w.set_rise_for(9, 0, None).is_err() && w.set_rise_for(host, 40, None).is_err());
    assert_eq!(
        (
            w.next_event(0),
            w.next_event(10),
            w.next_event(20),
            w.next_event(24)
        ),
        (Some(10), Some(20), Some(24), None)
    );
    assert_eq!(w.edges(host, 0, 0), [(10, true), (20, false)]);
    assert!(w.edges(host, 40, 0).is_empty() && w.edges(7, 0, 0).is_empty());
    assert_eq!(w.version(), 4);
    assert!(w.drive_source(host, 32, true, 0).is_err() && w.drive_source(5, 0, true, 0).is_err());
}

#[test]
fn a_schedule_replaces_a_sources_later_changes() {
    let w = Wires::new(&[1]).expect("wires");
    let host = w.add_source();
    w.schedule(host, Some(0), &[(10, 1), (20, 0), (30, 3)], 3)
        .expect("schedule");
    assert_eq!((w.low_at(15), w.low_at(25), w.low_at(30)), (1, 0, 3));
    let v = w.version();
    w.schedule(host, Some(20), &[(40, 2)], 3).expect("again");
    assert_eq!((w.low_at(30), w.low_at(40)), (0, 2));
    assert!(w.version() > v);
    w.schedule(host, Some(0), &[(5, 1)], 1).expect("one line");
    assert_eq!((w.low_at(5), w.low_at(40)), (1, 3));
    w.schedule(host, None, &[], u32::MAX).expect("forget all");
    assert_eq!(w.low_at(40), 0);
    assert!(w.schedule(4, None, &[], 1).is_err());
}

#[test]
fn devices_reach_the_wires_at_their_access_point() {
    let w = Wires::new(&[1, 2]).expect("wires");
    assert!(w.set_access(1, 1, 2).is_err());
    assert!(w.set_access(0, 2, 2).is_err() && w.set_access(0, 1, 0).is_err());
    assert!(w.set_access(3, 0, 1).is_err());
    w.set_access(0, 1, 2).expect("mid-cycle");
    assert_eq!((w.access_tick(0, 3), w.access_tick(1, 3)), (7, 3));
    wire(&w, 0).drive(5, true, 3);
    assert_eq!((w.low_at(6), w.low_at(7)), (0, 1 << 5));
    assert!(wire(&w, 0).level(5, 2) && !wire(&w, 0).level(5, 3));
}

#[test]
fn jittered_reads_are_seeded_and_only_where_asked() {
    let reads = |seed: u64| {
        let w = Wires::new(&[1]).expect("wires");
        let host = w.add_source();
        w.drive_source(host, 0, true, 100).expect("drive");
        w.set_jitter(0, 5, seed).expect("jitter");
        let r = wire(&w, 0);
        let plain: Vec<bool> = (0..20).map(|_| r.level(0, 100)).collect();
        let jit: Vec<bool> = (0..64).map(|_| r.level_jittered(0, 100)).collect();
        (plain, jit)
    };
    let (plain, a) = reads(1);
    assert!(plain.iter().all(|&h| !h));
    assert!(a.iter().any(|&h| h) && a.iter().any(|&h| !h));
    assert_eq!(reads(1).1, a);
    assert_ne!(reads(2).1, a);
    let w = Wires::new(&[1]).expect("wires");
    assert!(w.set_jitter(1, 1, 0).is_err());
    assert!(wire(&w, 0).level_jittered(0, 0) && wire(&w, 0).level(40, 0));
}

#[test]
fn an_edge_is_the_first_sample_at_another_level() {
    let w = Wires::new(&[1, 4]).expect("wires");
    let host = w.add_source();
    w.set_rise(2, 3).expect("rise");
    w.set_access(0, 1, 2).expect("mid-cycle");
    w.schedule(host, Some(0), &[(9, 4), (13, 0), (30, 4), (31, 0)], 4)
        .expect("pulses");
    let r = wire(&w, 0);
    assert_eq!(r.edge(2, 0), Some((2, false)));
    assert_eq!(r.edge(2, 2), Some((4, true)));
    assert_eq!(r.edge(2, 4), Some((7, false)));
    assert_eq!(r.edge(2, 7), Some((8, true)));
    assert_eq!(r.edge(2, 8), None);
    assert_eq!((r.edge(40, 0), w.edge(0, 40, 0)), (None, None));
    w.schedule(host, Some(31), &[(40, 4), (41, 0)], 4)
        .expect("short");
    w.set_rise(2, 0).expect("no rise");
    assert_eq!(r.edge(2, 8), None);
}

#[test]
fn a_gate_follows_its_input_at_the_inputs_own_edges() {
    let w = Wires::new(&[1, 2]).expect("wires");
    let host = w.add_source();
    w.set_rise(1, 2).expect("rise");
    let drive = wire(&w, 1);
    assert!(drive.gate(1, 3, false, 0));
    assert!(!drive.gate(1, 1, false, 0) && w.gate(4, 1, 3, false, 0).is_err());
    assert!(w.gate(1, 40, 3, false, 0).is_err());
    w.drive_source(host, 3, true, 101).expect("atn");
    assert_eq!((w.low_at(100) & 2, w.low_at(101) & 2), (0, 2));
    w.drive_source(host, 3, false, 151).expect("atn off");
    assert_eq!((w.low_at(152) & 2, w.low_at(153) & 2), (2, 0));
    assert!(drive.gate(1, 3, true, 200));
    assert_eq!((w.low_at(199), w.low_at(200)), (0, 2));
    let gate = (w.sources() - 1) as u32;
    assert!(w.drive_source(gate, 1, true, 0).is_err());
    assert_eq!(
        w.edges(gate, 1, 0),
        [(101, true), (151, false), (200, true)]
    );
}

#[test]
fn a_device_schedules_its_own_changes_in_its_cycles() {
    let w = Wires::new(&[1, 2]).expect("wires");
    let r = wire(&w, 1);
    assert!(r.schedule(0, &[(10, 1), (12, 0), (20, 1)], 1));
    assert_eq!(
        (w.low_at(9), w.low_at(10), w.low_at(12), w.low_at(20)),
        (0, 1, 0, 1)
    );
    assert!(r.schedule(9, &[], 1));
    assert_eq!(w.low_at(20), 0);
    assert!(!wire(&w, 4).schedule(0, &[], 1));
    assert!(w.schedule_cycles(1, 0, &[], 1).is_ok());
}

#[test]
fn run_until_stops_at_the_first_change_of_a_watched_line() {
    let (m0, m1) = (FlatMemory::new(), FlatMemory::new());
    let (mut c0, mut c1) = (Cpu::new(), Cpu::new());
    let w = Wires::new(&[2, 3]).expect("wires");
    let host = w.add_source();
    w.set_rise(1, 7).expect("rise");
    w.schedule(host, None, &[(100, 1), (300, 0), (400, 2), (410, 0)], 3)
        .expect("host");
    let cores = vec![nop_core(&mut c0, &m0, 2, 0), nop_core(&mut c1, &m1, 3, 1)];
    let mut s = System::new(&w, cores, 7).expect("system");
    assert_eq!(s.run_until(1, 1000), Some(100));
    let lead = s.core(0).cycles();
    assert!(w.tick_of(0, lead) >= 100 && w.tick_of(0, lead - 7) < 100);
    let lag = s.core(1).cycles();
    assert!(w.tick_of(1, lag - 7) < 100 && w.tick_of(1, lag) >= 100);
    assert_eq!(s.run_until(2, 1000), Some(400));
    assert!(w.tick_of(0, s.core(0).cycles()) > 417);
    assert_eq!(s.run_until(2, 1000), None);
    assert!(w.tick_of(0, s.core(0).cycles()) >= 1000);
    s.run(10);
    let saved = s.save();
    s.load(&saved).expect("load");
    assert_eq!(w.sources(), 3);
}

#[test]
fn run_until_with_the_leader_alone_and_a_change_already_scheduled_past_the_limit() {
    let m = FlatMemory::new();
    let mut c = Cpu::new();
    let w = Wires::new(&[1]).expect("wires");
    let host = w.add_source();
    w.drive_source(host, 4, true, 50).expect("drive");
    let mut s = System::new(&w, vec![nop_core(&mut c, &m, 1, 0)], 1000).expect("system");
    assert_eq!(s.run_until(1 << 4, 49), None);
    assert_eq!(s.run_until(1 << 4, 1000), Some(50));
    assert_eq!(s.run_until(1, 60), None);
}

#[test]
fn the_wires_state_keeps_sources_gates_and_settings() {
    let (m0, m1) = (FlatMemory::new(), FlatMemory::new());
    let (mut c0, mut c1) = (Cpu::new(), Cpu::new());
    let w = Wires::with_clocks(&[&[2, 4], &[8]]).expect("wires");
    let host = w.add_source();
    w.set_rise(0, 3).expect("rise");
    w.set_rise_for(host, 1, Some(1)).expect("own");
    w.set_access(0, 1, 2).expect("access");
    w.set_jitter(0, 1, 9).expect("jitter");
    w.set_history(10);
    w.gate(0, 2, 0, false, 0).expect("gate");
    w.drive_source(host, 0, true, 5).expect("drive");
    let cores = vec![nop_core(&mut c0, &m0, 2, 0), nop_core(&mut c1, &m1, 8, 1)];
    let mut s = System::new(&w, cores, 1000).expect("system");
    s.run(20);
    let saved = s.save();
    let low = w.low_at(8);
    w.drive_source(host, 0, false, 60).expect("release");
    w.set_rise(0, 0).expect("rise");
    s.load(&saved).expect("load");
    assert_eq!((w.low_at(8), w.sources()), (low, 4));
    assert_eq!(w.low_at(100) & 5, 5);
    for cut in [saved.len() - 1, saved.len() - 13, saved.len() / 2] {
        assert!(s.load(&saved[..cut]).is_err());
    }
}

#[test]
fn run_until_leaves_a_fast_lagger_at_the_change_not_at_the_leaders_boundary() {
    let (m0, m1) = (FlatMemory::new(), FlatMemory::new());
    let (mut c0, mut c1) = (Cpu::new(), Cpu::new());
    let w = Wires::new(&[1, 10]).expect("wires");
    let host = w.add_source();
    w.drive_source(host, 0, true, 100).expect("drive");
    let cores = vec![nop_core(&mut c0, &m0, 1, 0), nop_core(&mut c1, &m1, 10, 1)];
    let mut s = System::new(&w, cores, 1000).expect("system");
    assert_eq!(s.run_until(1, 1000), Some(100));
    assert_eq!(
        (w.tick_of(0, s.core(0).cycles()), s.core(1).cycles()),
        (140, 105)
    );
    s.run(1);
    assert_eq!(s.core(1).cycles(), 210);
}

#[test]
fn the_wires_alone_save_and_load_into_wires_of_the_same_shape() {
    let w = Wires::with_clocks(&[&[2, 4], &[8]]).expect("wires");
    let host = w.add_source();
    w.set_rise(0, 3).expect("rise");
    w.gate(0, 2, 0, false, 0).expect("gate");
    w.drive_source(host, 0, true, 5).expect("drive");
    w.drive(1, 1, true, 3);
    let saved = w.save();
    let other = Wires::with_clocks(&[&[2, 4], &[8]]).expect("wires");
    other.load(&saved).expect("load");
    assert_eq!(other.save(), saved);
    assert_eq!(other.sources(), 4);
    for t in [0, 4, 5, 8, 12, 20, 100] {
        assert_eq!(other.low_at(t), w.low_at(t));
    }
    w.drive_source(host, 0, false, 60).expect("release");
    let v = w.version();
    w.load(&saved).expect("reload");
    assert_eq!(w.save(), saved);
    assert!(w.version() > v);
    let before = other.save();
    let mut long = saved.clone();
    long.push(0);
    let mut old = saved.clone();
    old[0] ^= 1;
    for bad in [&saved[..saved.len() - 1], &saved[..3], &long[..], &old[..]] {
        assert!(other.load(bad).is_err());
        assert_eq!(other.save(), before);
    }
    let fewer = Wires::with_clocks(&[&[2, 4]]).expect("wires");
    assert!(fewer.load(&saved).is_err());
    let clocks = Wires::with_clocks(&[&[3], &[8]]).expect("wires");
    assert!(clocks.load(&saved).is_err());
}

/// A core parked past any time the others reach, as an embedder's tick-rate core.
struct Parked(u64);

impl Core for Parked {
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

#[test]
fn a_parked_lagger_changes_no_run_until() {
    let changes = [(40, 1), (90, 3), (95, 2), (200, 0), (260, 4), (300, 0)];
    let mut got = Vec::new();
    for parked in [false, true] {
        let m = FlatMemory::new();
        let mut c = Cpu::new();
        let (w, x) = if parked {
            (Wires::new(&[2, 3]).expect("wires"), 3)
        } else {
            (Wires::new(&[2]).expect("wires"), 1)
        };
        let host = w.add_source();
        w.set_rise(1, 5 * x).expect("rise");
        let scaled: Vec<(u64, u32)> = changes.iter().map(|&(t, l)| (t * x, l)).collect();
        w.schedule(host, None, &scaled, 7).expect("host");
        let mut cores = vec![nop_core(&mut c, &m, 2, 0)];
        if parked {
            cores.push(Box::new(Parked(3)));
        }
        let mut s = System::new(&w, cores, 13).expect("system");
        let mut seen = Vec::new();
        for mask in [1, 2, 4, 7, 2, 1] {
            let hit = s.run_until(mask, 1000 * x).map(|t| t / x);
            seen.push((hit, s.core(0).cycles(), w.low_at(s.now())));
        }
        s.run(500);
        seen.push((
            w.next_event(0).map(|t| t / x),
            s.core(0).cycles(),
            w.low_at(s.now()),
        ));
        got.push(seen);
    }
    assert_eq!(got[0], got[1]);
    assert!(got[0].iter().filter(|g| g.0.is_some()).count() >= 4);
}

#[test]
fn a_lines_version_moves_only_with_its_own_drives_and_rise_times() {
    let w = Wires::new(&[1]).expect("wires");
    let host = w.add_source();
    let watched = 1 << 4 | 1 << 5;
    let mut v = w.version_of(watched);
    let mut moved = |w: &Wires| {
        let now = w.version_of(watched);
        let m = now != v;
        v = now;
        m
    };
    w.drive(0, 1, true, 3);
    w.drive_source(host, 2, true, 4).expect("drive");
    w.schedule(host, None, &[(9, 1 << 2)], 1 << 2 | 1 << 3)
        .expect("other lines");
    w.set_rise(1, 4).expect("rise");
    w.set_rise_for(host, 2, Some(3)).expect("own");
    assert!(!moved(&w));
    w.drive(0, 4, true, 5);
    assert!(moved(&w));
    w.drive(0, 4, true, 6);
    assert!(!moved(&w));
    w.drive_source(host, 5, true, 7).expect("drive");
    assert!(moved(&w));
    w.schedule(host, Some(7), &[(12, 0)], 1 << 5)
        .expect("schedule");
    assert!(moved(&w));
    w.set_rise(4, 2).expect("rise");
    assert!(moved(&w));
    w.set_rise_for(host, 5, Some(1)).expect("own");
    assert!(moved(&w));
    w.gate(0, 4, 2, false, 0).expect("gate");
    assert!(moved(&w));
    w.drive(0, 1, false, 20);
    assert!(!moved(&w));
    let saved = w.save();
    w.load(&saved).expect("load");
    assert!(moved(&w));
    assert_eq!(w.version_of(0), 0);
}

#[test]
fn a_run_from_a_loaded_state_saves_the_same_bytes() {
    let m = FlatMemory::new();
    let mut c = Cpu::new();
    let w = Wires::new(&[1]).expect("wires");
    let host = w.add_source();
    let toggles: Vec<(u64, u32)> = (1..400).map(|i| (i * 997, i as u32 & 1)).collect();
    w.schedule(host, None, &toggles, 1).expect("host");
    let mut s = System::new(&w, vec![nop_core(&mut c, &m, 1, 0)], 1000).expect("system");
    s.run(150_001);
    let state = s.save();
    let mut runs = Vec::new();
    for _ in 0..2 {
        let hits: Vec<Option<u64>> = [(2, 300_000), (1, 400_000), (2, 700_000)]
            .iter()
            .map(|&(mask, limit)| s.run_until(mask, limit))
            .collect();
        runs.push((hits, s.save()));
        s.load(&state).expect("load");
    }
    assert_eq!(runs[0], runs[1]);
    assert!(runs[0].1.len() < state.len());
}

#[test]
fn a_canonical_save_is_the_same_for_wires_that_agree_from_its_horizon_on() {
    let toggles: Vec<(u64, u32)> = (1..300).map(|i| (i * 331, i as u32 & 3)).collect();
    let make = || {
        let w = Wires::new(&[1, 2]).expect("wires");
        let host = w.add_source();
        w.set_rise(1, 40).expect("rise");
        w.set_history(500);
        w.schedule(host, None, &toggles, 3).expect("host");
        w
    };
    let (ma, mb) = (FlatMemory::new(), FlatMemory::new());
    let (mut a0, mut a1, mut b0, mut b1) = (Cpu::new(), Cpu::new(), Cpu::new(), Cpu::new());
    let (wa, wb) = (make(), make());
    let mut sa = System::new(
        &wa,
        vec![nop_core(&mut a0, &ma, 1, 0), nop_core(&mut a1, &ma, 2, 1)],
        50,
    )
    .expect("system");
    let mut sb = System::new(
        &wb,
        vec![nop_core(&mut b0, &mb, 1, 0), nop_core(&mut b1, &mb, 2, 1)],
        7,
    )
    .expect("system");
    sa.run(20_000);
    let whole = sa.save();
    sb.load(&whole).expect("load");
    let at = sa.now();
    assert_eq!(wa.horizon(at), at - 500);
    let canon = wa.save_canonical(at);
    assert!(canon.len() < wa.save().len());
    wb.load(&canon).expect("canonical load");
    assert_ne!(wa.save(), wb.save());
    assert_eq!(wb.save_canonical(at), canon);
    assert_eq!(wb.save_canonical(at), wb.save_canonical(at));
    for (mask, limit) in [(1, 60_000), (2, 70_000), (3, 90_000)] {
        assert_eq!(sa.run_until(mask, limit), sb.run_until(mask, limit));
        assert_eq!(sa.now(), sb.now());
        let at = sa.now();
        assert_eq!(wa.save_canonical(at), wb.save_canonical(at));
        for t in [at - 40, at, at + 300] {
            assert_eq!(wa.low_at(t), wb.low_at(t));
        }
    }
}

#[test]
fn a_canonical_save_forgets_a_past_no_read_can_reach() {
    let canon = |pulse: bool, armed: bool| {
        let w = Wires::new(&[1]).expect("wires");
        let host = w.add_source();
        w.set_history(100);
        if pulse {
            w.drive_source(host, 2, true, 10).expect("assert");
            w.drive_source(host, 2, false, 20).expect("release");
        }
        w.gate(0, 3, 4, armed, 30).expect("gate");
        w.gate(0, 3, 4, false, 40).expect("gate");
        (w.save_canonical(1_000), w.save())
    };
    let (quiet, quiet_all) = canon(false, false);
    let (busy, busy_all) = canon(true, true);
    assert_ne!(quiet_all, busy_all);
    assert_eq!(quiet, busy);
    let w = Wires::new(&[1]).expect("wires");
    w.load(&busy).expect("load");
    assert_eq!(w.save_canonical(1_000), quiet);
}
