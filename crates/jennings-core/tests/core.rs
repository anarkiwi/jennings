use std::cell::RefCell;

use jennings_core::{
    access_key, run_to_rts, run_until, Access, Accesses, Breaks, Bus, Cond, Cpu, FlatMemory, Hit,
    Hooks, NoHooks, Periodic, RamBus, Raster, Remap, Stop, Until, Watch, WatchBus, AS_IS,
    LINES_STATE, ZERO,
};

fn ram(prog: &[(u16, &[u8])]) -> Box<[u8; 0x10000]> {
    let mut m = Box::new([0u8; 0x10000]);
    for (org, code) in prog {
        m[*org as usize..*org as usize + code.len()].copy_from_slice(code);
    }
    m
}

#[test]
fn step_charges_page_cross_and_branch_extras() {
    // LDA $10FF,X (X=1, crosses) ; BNE -$80 from $1003 (taken, crosses to $0F85) ; LDA ($10),Y
    let mut m = ram(&[(0x1000, &[0xBD, 0xFF, 0x10, 0xD0, 0x80])]);
    let mut c = Cpu::new();
    c.pc = 0x1000;
    c.x = 1;
    m[0x1100] = 7;
    assert_eq!(c.step(&mut *m), 5);
    assert_eq!((c.a, c.z), (7, 0));
    assert_eq!(c.step(&mut *m), 4);
    assert_eq!(c.pc, 0x0F85);
    m[0x0F85..0x0F87].copy_from_slice(&[0xB1, 0x10]);
    m[0x10..0x12].copy_from_slice(&[0xF0, 0x20]);
    c.y = 0x20;
    assert_eq!(c.step(&mut *m), 6);
    assert_eq!(c.cycles, 15);
}

#[test]
fn interrupts_jam_and_reset() {
    let mut m = ram(&[
        (0xFFFA, &[0x00, 0x50, 0x00, 0x40, 0x00, 0x30]),
        (0x1000, &[0x02]),
    ]);
    let mut c = Cpu::new();
    c.reset(&mut *m, None);
    assert_eq!(c.pc, 0x4000);
    c.pc = 0x1000;
    assert_eq!(c.step(&mut *m), 2);
    assert!(c.jammed && c.jams == 1 && c.pc == 0x1001);
    assert_eq!(c.irq(&mut *m), 7);
    assert_eq!((c.pc, c.sp, m[0x1FD], c.i), (0x3000, 0xFC, 0x20, 1));
    assert_eq!(c.irq(&mut *m), 0);
    assert_eq!(c.nmi(&mut *m), 7);
    assert_eq!(c.pc, 0x5000);
    c.set_p(0xFF);
    assert_eq!(c.p(), 0xFF);
    c.set_p(0x00);
    assert_eq!(c.p(), 0x30);
    assert_eq!(Cpu::default(), Cpu::new());
}

#[test]
fn drivers_stop_where_asked() {
    // JSR $2000 ; JAM ; ... $2000: INX ; RTS
    let mut m = ram(&[(0x1000, &[0x20, 0x00, 0x20, 0x02]), (0x2000, &[0xE8, 0x60])]);
    let mut c = Cpu::new();
    c.pc = 0x1000;
    let pcs = Breaks::at([0x2001]);
    let mut u = Until {
        breaks: Some(&pcs),
        ..Until::default()
    };
    assert_eq!(run_until(&mut c, &mut *m, &mut u, || false), Stop::Pc);
    let mut u = Until {
        stop_on_jam: true,
        ..Until::default()
    };
    assert_eq!(run_until(&mut c, &mut *m, &mut u, || false), Stop::Jam);
    let mut u = Until {
        max_cycles: Some(1),
        ..Until::default()
    };
    assert_eq!(run_until(&mut c, &mut *m, &mut u, || false), Stop::Cycles);
    assert_eq!(
        run_until(&mut c, &mut *m, &mut Until::default(), || true),
        Stop::Stopped
    );
    c.sp = 0xF0;
    let r = run_to_rts(&mut c, &mut *m, 0x2000, 9, None, 100, None, || false);
    assert_eq!((r, c.pc, c.a, c.sp), (Stop::Sp, 0x0002, 9, 0xF0));
    let r = run_to_rts(&mut c, &mut *m, 0x2000, 9, Some(&pcs), 100, None, || false);
    assert_eq!((r, c.pc), (Stop::Pc, 0x2001));
}

fn watching(lo: u16, hi: u32, read: bool, cond: Cond) -> Breaks {
    let mut b = Breaks::default();
    b.watch(Watch {
        lo,
        hi,
        read,
        write: !read,
        cond,
    });
    b
}

/// Run the breakpoint program from its start on `b` until it stops.
fn run_breaks(b: &Breaks, steps: Option<u64>) -> (Stop, Cpu) {
    // LDX #1 ; LDA $20 ; STA $3000,X ; INC $40 ; JMP *
    let mut m = ram(&[(
        0x1000,
        &[
            0xA2, 0x01, 0xA5, 0x20, 0x9D, 0x00, 0x30, 0xE6, 0x40, 0x4C, 0x09, 0x10,
        ],
    )]);
    m[0x20] = 0x7F;
    m[0x40] = 5;
    let mut c = Cpu::new();
    c.pc = 0x1000;
    let mut u = Until {
        breaks: Some(b),
        max_cycles: Some(100),
        max_steps: steps,
        ..Until::default()
    };
    let s = if b.has_watches() {
        run_until(&mut c, &mut WatchBus::new(&mut *m, b), &mut u, || false)
    } else {
        run_until(&mut c, &mut *m, &mut u, || false)
    };
    (s, c)
}

#[test]
fn watchpoints_stop_after_the_access_with_its_bus_cycle() {
    let b = watching(0x20, 0x21, true, Cond::ANY);
    let (s, c) = run_breaks(&b, None);
    let hit = Hit {
        pc: 0x1002,
        addr: 0x20,
        value: 0x7F,
        write: false,
        cycle: 2 + 2,
    };
    assert_eq!((s, c.pc, b.hit()), (Stop::Read, 0x1004, Some(hit)));
    let b = watching(0x3000, 0x3100, false, Cond::eq(0x7F));
    let (s, c) = run_breaks(&b, None);
    let hit = Hit {
        pc: 0x1004,
        addr: 0x3001,
        value: 0x7F,
        write: true,
        cycle: 5 + 4,
    };
    assert_eq!((s, c.pc, b.hit()), (Stop::Write, 0x1007, Some(hit)));
    let b = watching(0x3001, 0x3002, false, Cond::eq(0x99));
    assert_eq!((run_breaks(&b, None).0, b.hit()), (Stop::Cycles, None));
    let changed = Cond {
        changed: true,
        ..Cond::ANY
    };
    let b = watching(0x40, 0x41, false, changed);
    let (s, _) = run_breaks(&b, None);
    assert_eq!(
        (s, b.hit().map(|h| (h.pc, h.value))),
        (Stop::Write, Some((0x1007, 6)))
    );
    let b = watching(
        0x40,
        0x41,
        false,
        Cond {
            unequal: true,
            ..Cond::eq(6)
        },
    );
    assert_eq!(run_breaks(&b, None).0, Stop::Cycles);
}

#[test]
fn execute_breakpoints_and_steps_stop_before_the_instruction() {
    let mut b = Breaks::default();
    b.exec_range(0x1007, 0x1008);
    let (s, c) = run_breaks(&b, None);
    let hit = Hit {
        pc: 0x1007,
        addr: 0x1007,
        value: 0xE6,
        write: false,
        cycle: 2 + 3 + 5,
    };
    assert_eq!((s, c.pc, b.hit()), (Stop::Pc, 0x1007, Some(hit)));
    let (s, c) = run_breaks(&Breaks::default(), Some(2));
    assert_eq!((s, c.pc, c.steps), (Stop::Steps, 0x1004, 2));
    b.clear_hit();
    assert_eq!(b.clone().hit(), None);
    b.record(hit);
    assert_eq!(b.clone().hit(), Some(hit));
    assert!(b.has_exec() && !b.has_watches() && !Breaks::default().has_exec());
}

#[test]
fn conditions_mask_negate_and_need_a_change() {
    let c = Cond {
        mask: 0xF0,
        value: 0x30,
        unequal: false,
        changed: false,
    };
    assert!(c.holds(0x3F, 0) && !c.holds(0x4F, 0));
    assert!(Cond { unequal: true, ..c }.holds(0x4F, 0));
    assert!(!Cond { changed: true, ..c }.holds(0x31, 0x31));
    assert!(Cond::ANY.holds(0xAB, 0xAB));
}

#[derive(Default)]
struct Log(RefCell<Vec<(char, u16, u8, Access)>>);

impl Hooks for &Log {
    fn read_hit(&mut self, _m: &FlatMemory, a: u16, k: Access) -> Option<u8> {
        self.0.borrow_mut().push(('r', a, 0, k));
        (a == 0xC000).then_some(0x42)
    }
    fn write_hit(&mut self, m: &FlatMemory, a: u16, v: u8, k: Access) -> u8 {
        self.0.borrow_mut().push(('w', a, v, k));
        m.set_page(0xE, None);
        v ^ 0xFF
    }
    fn observe_load(&mut self, _m: &FlatMemory, a: u16) {
        self.0.borrow_mut().push(('l', a, 0, Access::Data));
    }
    fn observe_store(&mut self, _m: &FlatMemory, a: u16, v: u8) {
        self.0.borrow_mut().push(('s', a, v, Access::Data));
    }
}

#[test]
fn flat_memory_pages_watches_observers() {
    let m = FlatMemory::default();
    m.set_page(0xE, Some(&[0xEA; 0x1000]));
    assert!(m.page_mapped(0xE));
    // LDA $C000 ; STA $E000 ; PHA ; JMP ($C0FF)
    for (i, b) in [0xAD, 0x00, 0xC0, 0x8D, 0x00, 0xE0, 0x48, 0x6C, 0xFF, 0xC0]
        .iter()
        .enumerate()
    {
        m.set_ram(0x1000 + i as u16, *b);
    }
    m.watch_read(0xC000, true);
    m.watch_read(0xC0FF, true);
    m.watch_write(0xE000, true);
    m.observe_load(0xC000, true);
    m.observe_store(0xE000, true);
    m.watch_write(0x01FF, true);
    let log = Log::default();
    let mut h = &log;
    let mut c = Cpu::new();
    c.pc = 0x1000;
    {
        let mut bus = m.bus(&mut h);
        for _ in 0..4 {
            c.step(&mut bus);
        }
    }
    assert_eq!(m.last_load(), Some(0xC000));
    assert_eq!(m.ram(0xE000), 0x42 ^ 0xFF);
    assert!(!m.page_mapped(0xE));
    assert_eq!(
        *log.0.borrow(),
        vec![
            ('r', 0xC000, 0, Access::Data),
            ('l', 0xC000, 0, Access::Data),
            ('w', 0xE000, 0x42, Access::Data),
            ('s', 0xE000, 0x42, Access::Data),
            ('w', 0x01FF, 0x42, Access::Stack),
            ('r', 0xC0FF, 0, Access::Other),
            ('r', 0xC000, 0, Access::Other),
        ]
    );
    assert_eq!(m.peek(&mut NoHooks, 0xC000), 0);
    m.poke(&mut NoHooks, 0xE000, 5);
    assert_eq!(m.ram(0xE000), 5);
}

#[test]
fn io_blocks_and_raster() {
    // A counter at $9F12 with its bit 8 in bit 6 of $8F11, I/O at $8000-$9FFF.
    let model = Raster {
        counter: 0x9F12,
        control: 0x8F11,
        high_bit: 6,
        cycles_per_line: 50,
        lines: 300,
    };
    let m = FlatMemory::new();
    m.set_ram(0x8F11, 0xBB);
    m.set_raster(Some(model));
    assert_eq!(m.raster(), Some(model));
    m.set_now(50 * 290);
    assert_eq!(m.peek(&mut NoHooks, 0x9F12), 0);
    m.set_io(0b11 << 8);
    assert_eq!(m.io(), 0x0300);
    assert_eq!(m.now(), 50 * 290);
    assert_eq!(m.peek(&mut NoHooks, 0x9F12), (290 & 0xFF) as u8);
    assert_eq!(m.peek(&mut NoHooks, 0x8F11), 0xFB);
    m.set_now(50 * (300 + 7));
    assert_eq!(m.peek(&mut NoHooks, 0x9F12), 7);
    assert_eq!(m.peek(&mut NoHooks, 0x8F11), 0xBB);
    assert_eq!(m.peek(&mut NoHooks, 0xB012), 0);
    assert_eq!(m.peek(&mut NoHooks, 0x9F13), 0);
    m.poke(&mut NoHooks, 0x9400, 9);
    assert_eq!(m.ram(0x9400), 9);
    m.set_io(0b01 << 8);
    m.set_now(50 * 290);
    assert_eq!(m.peek(&mut NoHooks, 0x9F12), 0);
    assert_eq!(m.peek(&mut NoHooks, 0x8F11), 0xFB);
    m.set_io(0b11 << 8);
    m.set_raster(None);
    assert_eq!(m.peek(&mut NoHooks, 0x9F12), 0);
    assert_eq!(m.peek(&mut NoHooks, 0x8F11), 0xBB);
}

#[test]
fn bus_defaults_route_to_read_write() {
    struct Plain([u8; 0x10000]);
    impl Bus for Plain {
        fn read(&mut self, a: u16) -> u8 {
            self.0[a as usize]
        }
        fn write(&mut self, a: u16, v: u8) {
            self.0[a as usize] = v
        }
    }
    let mut b = Plain([0; 0x10000]);
    b.store(1, 2);
    b.stack_write(0x1FF, 3);
    assert_eq!((b.load(1), b.stack_read(0x1FF), b.fetch(1)), (2, 3, 2));
    b.sync(&Cpu::new());
}

#[test]
fn periodic_irq_fires_on_schedule_and_drops_when_masked() {
    // $1000: JMP $1000 ; IRQ handler $3000: RTI
    let mut m = ram(&[
        (0x1000, &[0x4C, 0x00, 0x10]),
        (0xFFFE, &[0x00, 0x30]),
        (0x3000, &[0x40]),
    ]);
    let mut c = Cpu::new();
    c.pc = 0x1000;
    let p = Periodic {
        period: 30,
        due: 30,
    };
    let mut u = Until {
        max_cycles: Some(95),
        irq: Some(p),
        ..Until::default()
    };
    run_until(&mut c, &mut *m, &mut u, || false);
    assert_eq!(
        u.irq,
        Some(Periodic {
            period: 30,
            due: 120
        })
    );
    c.pc = 0x1000;
    c.sp = 0xFF;
    c.i = 1;
    let sp = c.sp;
    let mut u = Until {
        max_cycles: Some(30),
        irq: Some(p),
        ..Until::default()
    };
    run_until(&mut c, &mut *m, &mut u, || false);
    assert_eq!((c.sp, c.pc & 0xF000), (sp, 0x1000));
}

#[test]
fn idle_and_irq_stops() {
    // NOP ; JMP $1001 (idles) ; CLI at $2000
    let mut m = ram(&[(0x1000, &[0xEA, 0x4C, 0x01, 0x10]), (0x2000, &[0x58, 0xEA])]);
    let mut c = Cpu::new();
    c.pc = 0x1000;
    let mut u = Until {
        stop_on_idle: true,
        ..Until::default()
    };
    assert_eq!(run_until(&mut c, &mut *m, &mut u, || false), Stop::Idle);
    assert_eq!(c.pc, 0x1001);
    c.pc = 0x2000;
    c.i = 1;
    let mut u = Until {
        stop_on_irq: true,
        ..Until::default()
    };
    assert_eq!(run_until(&mut c, &mut *m, &mut u, || false), Stop::Irq);
    assert_eq!(c.pc, 0x2001);
}

fn observed_by_bus(m: &FlatMemory) -> (Vec<u16>, Vec<u16>) {
    let log = Log::default();
    let mut h = &log;
    let mut bus = m.bus(&mut h);
    for a in 0..=0xFFFFu16 {
        bus.load(a);
        bus.store(a, 0);
    }
    let (mut l, mut s) = (Vec::new(), Vec::new());
    for &(k, a, _, _) in log.0.borrow().iter() {
        match k {
            'l' => l.push(a),
            's' => s.push(a),
            _ => {}
        }
    }
    (l, s)
}

#[test]
fn observe_ranges_replace_and_match_per_address() {
    let cases: &[&[(u32, u32)]] = &[
        &[(0xE000, 0x10000)],
        &[(0x0000, 0x10000)],
        &[(0x003F, 0x0041), (0x0100, 0x0101), (0xB400, 0xB419)],
        &[(0x0005, 0x0005), (0x0080, 0x0040), (0xFFFF, 0x20000)],
        &[(0x0010, 0x0050), (0x0030, 0x0070)],
        &[],
    ];
    let m = FlatMemory::default();
    for (i, ranges) in cases.iter().enumerate() {
        let stores = cases[(i + 1) % cases.len()];
        m.observe_loads(ranges.iter().copied());
        m.observe_stores(stores.iter().copied());
        let want = |rs: &[(u32, u32)]| -> Vec<u16> {
            let reference = FlatMemory::default();
            for &(lo, hi) in rs {
                (lo..hi.min(0x10000)).for_each(|a| reference.observe_load(a as u16, true));
            }
            observed_by_bus(&reference).0
        };
        assert_eq!(observed_by_bus(&m), (want(ranges), want(stores)), "{i}");
    }
}

#[test]
fn accesses_log_data_and_redirect_sites() {
    // $1000 LDA $2005,X ; $1003 STA $2105,X ; $1006 LDA ($10),Y ; $1008 INC $2205 ; $100B PHA ; $100C PLA ; $100D RTS
    let mut m = ram(&[(
        0x1000,
        &[
            0xBD, 0x05, 0x20, 0x9D, 0x05, 0x21, 0xB1, 0x10, 0xEE, 0x05, 0x22, 0x48, 0x68, 0x60,
        ],
    )]);
    m[0x10..0x12].copy_from_slice(&[0x00, 0x23]);
    m[0x2005] = 9;
    m[0x2003] = 4;
    m[0x2205] = 7;
    m[0x2300] = 6;
    let table = |f: &dyn Fn(usize) -> i32| (0..0x10000).map(f).collect::<Vec<i32>>();
    let mut r = Remap::default();
    r.insert(
        0x1000,
        &table(&|a| if a == 0x2005 { 0x2003 } else { AS_IS }),
    );
    r.insert(0x1003, &table(&|a| if a == 0x2105 { ZERO } else { AS_IS }));
    r.insert(
        0x1006,
        &table(&|a| {
            if a < 0x100 || a == 0x2300 {
                ZERO
            } else {
                AS_IS
            }
        }),
    );
    r.insert(
        0x1008,
        &table(&|a| if a == 0x2205 { 0x2003 } else { AS_IS }),
    );
    r.insert(
        0x100B,
        &table(&|a| {
            if (0x100..0x200).contains(&a) {
                ZERO
            } else {
                AS_IS
            }
        }),
    );
    r.set_pointer_opcodes([0xB1]);
    let mut c = Cpu::new();
    let mut bus = Accesses::new(&mut *m, Some(&r));
    run_to_rts(&mut c, &mut bus, 0x1000, 0, None, 1000, None, || false);
    let log = bus.log;
    assert_eq!(
        log,
        [
            access_key(0x1000, false, 0x2005),
            access_key(0x1003, true, 0x2105),
            access_key(0x1006, false, 0x10),
            access_key(0x1006, false, 0x11),
            access_key(0x1006, false, 0x2300),
            access_key(0x1008, false, 0x2205),
            access_key(0x1008, true, 0x2205),
        ]
    );
    // The load read $2003, the store, the INC and PHA's push wrote nothing; PLA pulled 0.
    assert_eq!((m[0x2105], m[0x2205], m[0x1FD], c.a), (0, 7, 0, 0));
    let mut c = Cpu::new();
    let mut bus = Accesses::new(&mut *m, None);
    run_to_rts(&mut c, &mut bus, 0x1000, 0, None, 1000, None, || false);
    assert_eq!(bus.log, log);
    assert_eq!((m[0x2105], m[0x2205], m[0x1FD], c.a), (9, 8, 6, 6));
}

#[test]
fn remap_replaces_a_table() {
    let mut m = ram(&[(0x1000, &[0xAD, 0x05, 0x20, 0x60])]);
    m[0x2005] = 1;
    m[0x2006] = 2;
    let mut r = Remap::default();
    let to = |s: i32| {
        let mut t = vec![AS_IS; 0x10000];
        t[0x2005] = s;
        t
    };
    r.insert(0x1000, &to(ZERO));
    r.insert(0x1000, &to(0x2006));
    let mut c = Cpu::new();
    run_to_rts(
        &mut c,
        &mut Accesses::new(&mut *m, Some(&r)),
        0x1000,
        0,
        None,
        100,
        None,
        || false,
    );
    assert_eq!(c.a, 2);
}

#[test]
fn remap_keeps_zpx_pointer_bytes_indexed_by_x() {
    // $1000 LDX #$04 ; $1002 LDA ($10,X) ; $1004 RTS: the pointer is $14/$15, not $10/$11.
    let mut m = ram(&[(0x1000, &[0xA2, 0x04, 0xA1, 0x10, 0x60])]);
    m[0x14..0x16].copy_from_slice(&[0x10, 0x00]);
    m[0x2014..0x2016].copy_from_slice(&[0x10, 0x00]);
    m[0x10] = 9;
    m[0x2010] = 7;
    let t: Vec<i32> = (0..0x10000)
        .map(|a| if a < 0x100 { a + 0x2000 } else { AS_IS })
        .collect();
    let mut r = Remap::default();
    r.insert(0x1002, &t);
    r.set_pointer_opcodes([0xA1]);
    let mut c = Cpu::new();
    run_to_rts(
        &mut c,
        &mut Accesses::remapped(&mut *m, &r),
        0x1000,
        0,
        None,
        100,
        None,
        || false,
    );
    assert_eq!(c.a, 7);
}

#[test]
fn remapped_redirects_without_logging() {
    let prog: &[u8] = &[0xAD, 0x05, 0x20, 0x8D, 0x07, 0x20, 0x60];
    let mut t = vec![AS_IS; 0x10000];
    t[0x2005] = 0x2006;
    t[0x2007] = ZERO;
    let mut r = Remap::default();
    r.insert(0x1000, &t);
    r.insert(0x1003, &t);
    let run = |remapped: bool| {
        let mut m = ram(&[(0x1000, prog)]);
        m[0x2005] = 1;
        m[0x2006] = 2;
        let mut c = Cpu::new();
        let n = if remapped {
            let mut bus = Accesses::remapped(&mut *m, &r);
            run_to_rts(&mut c, &mut bus, 0x1000, 0, None, 100, None, || false);
            0
        } else {
            let mut bus = Accesses::new(&mut *m, Some(&r));
            run_to_rts(&mut c, &mut bus, 0x1000, 0, None, 100, None, || false);
            bus.log.len()
        };
        (c.a, m[0x2007], n)
    };
    assert_eq!(run(false), (2, 0, 2));
    assert_eq!(run(true), (2, 0, 0));
}

#[test]
fn digest_covers_the_spans_only() {
    let m = FlatMemory::new();
    let all = [(0u32, 0x10000u32)];
    let parts = [(0u32, 0x100u32), (0x200, 0x10000)];
    let (d0, p0) = (m.digest(all), m.digest(parts));
    m.set_ram(0x150, 1);
    assert_eq!(m.digest(parts), p0);
    assert_ne!(m.digest(all), d0);
    m.set_ram(0x150, 0);
    assert_eq!(m.digest(all), d0);
    for a in [0u16, 0x7, 0x1FF0, 0xFFFF] {
        m.set_ram(a, 0x80);
        assert_ne!(m.digest(all), d0, "{a:#x}");
        m.set_ram(a, 0);
    }
    assert_ne!(m.digest([(0, 0x8000), (0x8000, 0x10000)]), d0);
    assert_eq!(m.digest([(0x20000, 0x30000), (5, 5)]), m.digest([]));
}

#[test]
fn a_plain_memory_runs_on_its_ram_alone() {
    let mem = FlatMemory::new();
    mem.set_ram(0x1000, 0xAD);
    mem.set_ram(0x1001, 0x34);
    mem.set_ram(0x1002, 0x12);
    let mut bus = RamBus::of(&mem).expect("nothing mapped or watched");
    assert_eq!(bus.load(0x1000), 0xAD);
    bus.poke(0x2000, 5);
    assert_eq!((bus.peek(0x2000), mem.last_load()), (5, Some(0x1000)));
    mem.set_io(1 << 0xD);
    assert!(RamBus::of(&mem).is_none());
}

#[test]
fn lines_and_chip_settings_save_and_load_apart_from_the_registers() {
    let mut m = ram(&[(0x1000, &[0xEA, 0xEA])]);
    let mut c = Cpu::new();
    c.pc = 0x1000;
    c.magic = 0xFF;
    c.jam_halts = true;
    c.lines.set_irq(1 << 5, true, 3);
    c.lines.set_nmi(true, 9);
    c.step(&mut *m);
    let s = c.save_lines();
    assert_eq!(s.len(), LINES_STATE);
    let mut d = Cpu::new();
    d.load_lines(&s).unwrap();
    assert_eq!(
        (d.magic, d.jam_halts, d.lines.clone()),
        (0xFF, true, c.lines.clone())
    );
    assert!(d.load_lines(&s[1..]).is_err());
    assert!(c.lines.live && c.lines.nmi);
}

#[test]
fn a_held_irq_waits_for_cli_and_nmi_edges_are_taken_once() {
    let mut m = ram(&[
        (0xFFFA, &[0x00, 0x50, 0x00, 0x40, 0x00, 0x30]),
        (0x1000, &[0x78, 0x58, 0xEA, 0xEA]),
        (0x3000, &[0x58, 0xEA, 0xEA]),
        (0x5000, &[0xEA, 0xEA]),
    ]);
    let mut c = Cpu::new();
    c.pc = 0x1000;
    c.lines.set_irq(1, true, 0);
    assert_eq!(c.step(&mut *m), 2 + 7, "SEI polls with I clear");
    assert_eq!(c.pc, 0x3000);
    c.step(&mut *m);
    assert_eq!(c.pc, 0x3001, "CLI polls with I set");
    c.step(&mut *m);
    assert_eq!(c.pc, 0x3000);
    c.lines.set_irq(1, false, c.cycles);
    c.lines.set_nmi(true, c.cycles);
    c.step(&mut *m);
    assert_eq!(c.pc, 0x5000);
    c.step(&mut *m);
    assert_eq!(c.pc, 0x5001);
}

#[test]
fn cloned_breakpoints_keep_independent_rules_and_hits() {
    let mut original = watching(0x20, 0x21, true, Cond::ANY);
    assert_eq!(run_breaks(&original, None).0, Stop::Read);
    let copy = original.clone();
    assert_eq!(copy.hit(), original.hit());
    original.clear_hit();
    original.exec_at(0x1000);
    assert_eq!(run_breaks(&original, None).0, Stop::Pc);
    assert_eq!(copy.hit().unwrap().addr, 0x20);
    assert_eq!(run_breaks(&copy, None).0, Stop::Read);
    assert_eq!(original.hit().unwrap().addr, 0x1000);
}

#[test]
fn address_ranges_preserve_their_edges_and_clones() {
    let original = jennings_core::AddrSet::from_iter([1, 127]);
    let mut changed = original.clone();
    for (lo, hi) in [(2, 3), (61, 126), (128, 192), (192, 192), (65530, 70000)] {
        changed.insert_range(lo, hi);
    }
    for a in 0..=u16::MAX {
        assert_eq!(original.contains(a), matches!(a, 1 | 127));
        assert_eq!(
            changed.contains(a),
            matches!(a, 1..=2 | 61..=125 | 127..=191 | 65530..)
        );
    }
}
