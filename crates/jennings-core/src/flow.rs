//! Each opcode's data flow as the taint reads it, from deity-informant's di-sem (read off the
//! lifter's P-Code templates, as the core is generated from them).

use std::sync::LazyLock;

pub(crate) use di_sem::{BitRule, Kind};

/// An opcode's data flow over symbols: bit `r < 16` register `r`, 16/17 operand bytes 1/2,
/// `20 + k` the byte of load `k`. `outs` maps a register, `16 + k` store `k`'s byte or 31 a
/// branch's condition to its inputs; `load_addr`/`store_addr` give each access's address inputs;
/// `vals` is `outs` with each load depending only on the bytes it reads, not its address;
/// `bits` how each source's bits reach each output's (di-sem's bit rules).
pub(crate) struct Flow {
    pub kind: Kind,
    pub len: u8,
    pub outs: &'static [(u8, u32)],
    pub load_addr: &'static [u32],
    pub store_addr: &'static [u32],
    pub vals: &'static [(u8, u32)],
    pub bits: &'static [BitRule],
}

/// Every opcode's [`Flow`].
pub(crate) static FLOW: LazyLock<Vec<Flow>> = LazyLock::new(|| {
    di_sem::table()
        .iter()
        .map(|s| Flow {
            kind: s.kind,
            len: s.len,
            outs: &s.outs,
            load_addr: &s.load_addr,
            store_addr: &s.store_addr,
            vals: &s.vals,
            bits: &s.bits,
        })
        .collect()
});
