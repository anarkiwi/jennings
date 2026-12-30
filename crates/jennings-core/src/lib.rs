//! NMOS 6510 core whose opcode semantics are generated from deity-informant-6502's P-Code.
//!
//! [`Cpu::step`] runs one instruction on any [`Bus`]; [`FlatMemory`] is a banked bus over the
//! address space with watch sets; [`run`] holds the run-until drivers and [`breaks`] their breakpoints; [`device`] puts devices
//! on the bus; [`access`] logs and redirects data accesses. A core's state saves to bytes
//! ([`Cpu::save_state`], [`FlatMemory::save_state`]) for another crate to drive a copy of.

pub mod access;
pub mod breaks;
pub mod bus;
pub mod cpu;
pub mod device;
#[rustfmt::skip]
#[allow(clippy::all, unused_parens, unused_variables)]
mod cpu_gen;
pub mod flat;
pub mod run;
pub mod system;
mod timed;
#[rustfmt::skip]
mod timing_gen;

pub use access::{access_key, base_of, Accesses, Base, Redirect, Remap, AS_IS, ZERO};
pub use breaks::{Breaks, Cond, Hit, Watch, WatchBus};
pub use bus::Bus;
pub use cpu::{Cpu, LineOp, Lines, CPU_STATE, LINES_STATE, LINE_IRQ, LINE_NMI, LINE_SO, MAGIC};
pub use device::{DevBus, Device, Machine};
pub use flat::{Access, FlatBus, FlatMemory, Hooks, NoHooks, RamBus, Raster};
pub use run::{returned, run_to_rts, run_until, AddrSet, Periodic, Stop, Trace, Until, HOME};
pub use system::{Core, CpuCore, JnWires, System, Wire, Wires, LEVEL_JITTER};
