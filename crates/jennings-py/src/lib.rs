//! `jennings._core`: the native 6510 core and memory for Python.
//!
//! State lives in `UnsafeCell`/`Cell`s behind frozen pyclasses. Every Python
//! entry point holds the GIL; a driver additionally claims its core and memory
//! for the running thread, so other threads are refused while it runs detached
//! and only the running thread's watch callbacks may touch them.

use std::cell::{RefCell, UnsafeCell};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

mod machine;
mod system;

use jennings_core::device::access_offset;
use jennings_core::DevBus;
use jennings_core::Raster;
use jennings_core::{
    run_to_rts, run_until, Accesses, Breaks, Bus, Cond, Cpu, FlatBus, FlatMemory, Hit, LineOp,
    Periodic, RamBus, Remap, Stop, Trace, Until, Watch, WatchBus, CPU_STATE, LINES_STATE,
};
use jennings_machine::hooks::{PyHooks, Subs, Subscribers};
use machine::{PyMachine, PyMachineRun};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyRange, PyRangeMethods, PySlice, PyTuple};
use pyo3::{PyTraverseError, PyVisit};

const NO_IRQ: u64 = u64::MAX;

thread_local!(static TOKEN: u8 = const { 0 });

/// A flag shared by the threads that entered it ([`PyCancel`]): once raised, every drive those
/// threads run, or start, is asked to stop.
#[derive(Default)]
struct Scope {
    raised: AtomicBool,
    running: Mutex<Vec<usize>>,
}

thread_local!(static SCOPE: RefCell<Option<Arc<Scope>>> = const { RefCell::new(None) });

/// A drive's stop flag registered with this thread's [`Scope`] while it runs.
struct Entered(Option<(Arc<Scope>, usize)>);

impl Entered {
    /// Register `stop` with this thread's scope, if any, raised at once where it is.
    fn new(stop: &AtomicBool) -> Self {
        let scope = SCOPE.with(|s| s.borrow().clone());
        Entered(scope.map(|sc| {
            let at = stop as *const AtomicBool as usize;
            let mut running = sc.running.lock().unwrap_or_else(|e| e.into_inner());
            running.push(at);
            if sc.raised.load(Ordering::Acquire) {
                stop.store(true, Ordering::Relaxed);
            }
            drop(running);
            (sc, at)
        }))
    }
}

impl Drop for Entered {
    fn drop(&mut self) {
        if let Some((sc, at)) = &self.0 {
            let mut running = sc.running.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = running.iter().position(|p| p == at) {
                running.swap_remove(i);
            }
        }
    }
}

fn token() -> usize {
    TOKEN.with(|t| t as *const u8 as usize)
}

/// Idle (0) or the token of the thread running a driver.
#[derive(Default)]
struct Owner(AtomicUsize);

impl Owner {
    fn check(&self) -> PyResult<()> {
        match self.0.load(Ordering::Acquire) {
            0 => Ok(()),
            t if t == token() => Ok(()),
            _ => Err(PyRuntimeError::new_err(
                "in use by a driver on another thread",
            )),
        }
    }

    fn here(&self) -> bool {
        self.0.load(Ordering::Acquire) == token()
    }

    fn claim(&self) -> PyResult<Claim<'_>> {
        self.0
            .compare_exchange(0, token(), Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Claim(self))
            .map_err(|_| PyRuntimeError::new_err("a driver is already running on it"))
    }
}

struct Claim<'a>(&'a Owner);

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0 .0.store(0, Ordering::Release);
    }
}

/// 65536-byte banked memory for the native core (`jennings.memory.NativeMemory`).
///
/// py65-style ``mem[addr]``/``mem[a:b]`` read through the page table and the
/// read watches and write through the write watches; the buffer protocol
/// exposes the RAM itself. Watches have ``ObservableMemory`` semantics and fire
/// on every non-fetch access; :meth:`observe_data_access` sees data only.
#[pyclass(module = "jennings._core", name = "NativeMemory", frozen)]
pub struct Memory {
    flat: FlatMemory,
    subs: UnsafeCell<Subs>,
    owner: Owner,
    /// The exported buffer a `share=True` memory runs on; keeps it alive and pinned.
    _shared: Option<PyBuffer<u8>>,
    /// The access the last callback was called for: `write << 16 | addr`.
    hit: AtomicU32,
}

// SAFETY: every access holds the GIL; while a driver runs detached, `owner`
// refuses all threads but the driver's, whose callbacks re-attach first.
unsafe impl Sync for Memory {}

impl Memory {
    #[allow(clippy::mut_from_ref)]
    fn subs(&self, _py: Python<'_>) -> &mut Subs {
        // SAFETY: GIL held (token `_py`); no borrow is held across a call into Python.
        unsafe { &mut *self.subs.get() }
    }

    fn callbacks(&self, py: Python<'_>, addr: u16, read: bool) -> Vec<Py<PyAny>> {
        self.subs(py).callbacks(py, addr, read)
    }

    fn host<R>(&self, f: impl FnOnce(&mut PyHooks) -> R) -> PyResult<R> {
        self.owner.check()?;
        let mut h = PyHooks::new(self, None);
        let r = f(&mut h);
        h.take_err().map_or(Ok(r), Err)
    }

    fn index(addr: i64) -> u16 {
        (addr & 0xFFFF) as u16
    }
}

fn byte(v: i64) -> PyResult<u8> {
    u8::try_from(v).map_err(|_| PyValueError::new_err("byte must be in range(0, 256)"))
}

/// Bytes from any buffer (bytes, bytearray, memoryview, numpy) or iterable of ints.
fn octets(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        return buf.to_vec(obj.py());
    }
    obj.try_iter()?
        .map(|v| v.and_then(|v| v.extract::<i64>()).and_then(byte))
        .collect()
}

fn addrs(it: &Bound<'_, PyAny>) -> PyResult<Vec<u16>> {
    it.try_iter()?
        .map(|a| a.and_then(|a| a.extract::<i64>()).map(Memory::index))
        .collect()
}

/// Half-open spans of a contiguous `range` (wrapped mod 0x10000 like [`Memory::index`]),
/// or None for a stepped one.
fn range_spans(r: &Bound<'_, PyRange>) -> PyResult<Option<Vec<(u32, u32)>>> {
    let (lo, hi) = (r.start()?, r.stop()?);
    if r.step()? != 1 {
        return Ok(None);
    }
    let n = hi.saturating_sub(lo).clamp(0, 0x10000) as u32;
    let lo = Memory::index(lo as i64) as u32;
    Ok(Some(if lo + n <= 0x10000 {
        vec![(lo, lo + n)]
    } else {
        vec![(lo, 0x10000), (0, lo + n - 0x10000)]
    }))
}

/// An address filter as half-open spans: addresses, unit-step `range`s, or an iterable of both.
fn spans(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, u32)>> {
    if let Ok(r) = obj.cast::<PyRange>() {
        if let Some(v) = range_spans(r)? {
            return Ok(v);
        }
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        match item.cast::<PyRange>() {
            Ok(r) => match range_spans(r)? {
                Some(v) => out.extend(v),
                None => out.extend(addrs(r)?.into_iter().map(|a| (a as u32, a as u32 + 1))),
            },
            Err(_) => {
                let a = Memory::index(item.extract::<i64>()?) as u32;
                out.push((a, a + 1));
            }
        }
    }
    Ok(out)
}

#[pymethods]
impl Memory {
    #[new]
    #[pyo3(signature = (data=None, share=false))]
    fn new(data: Option<&Bound<'_, PyAny>>, share: bool) -> PyResult<Self> {
        if share {
            let Some(obj) = data else {
                return Err(PyValueError::new_err("share=True needs a buffer"));
            };
            let buf = PyBuffer::<u8>::get(obj)?;
            if buf.readonly() || buf.len_bytes() != 0x10000 || !buf.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "share=True needs a writable, contiguous 64 KiB buffer",
                ));
            }
            // SAFETY: 0x10000 writable bytes; `_shared` keeps the export (and its owner) alive and pinned.
            let flat = unsafe { FlatMemory::with_shared_ram(buf.buf_ptr() as *mut u8) };
            return Ok(Memory {
                flat,
                subs: UnsafeCell::default(),
                owner: Owner::default(),
                _shared: Some(buf),
                hit: AtomicU32::new(0),
            });
        }
        let m = Memory {
            flat: FlatMemory::new(),
            subs: UnsafeCell::default(),
            owner: Owner::default(),
            _shared: None,
            hit: AtomicU32::new(0),
        };
        if let Some(d) = data.map(octets).transpose()? {
            if d.len() > 0x10000 {
                return Err(PyValueError::new_err("more than 64 KiB"));
            }
            m.store(0, &d);
        }
        Ok(m)
    }

    fn __len__(&self) -> usize {
        0x10000
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        // SAFETY: the collector runs attached, and no borrow of `subs` spans a call into Python.
        let s = unsafe { &*self.subs.get() };
        for cb in s.read.values().chain(s.write.values()).flatten() {
            visit.call(cb)?;
        }
        visit.call(&s.on_load)?;
        visit.call(&s.on_store)
    }

    /// Drops every callback; armed addresses stay watched but read and write memory unchanged.
    fn __clear__(&self) {
        // SAFETY: as for `__traverse__`; the callbacks are dropped after the borrow ends.
        let _old = std::mem::take(unsafe { &mut *self.subs.get() });
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(s) = key.cast::<PySlice>() {
            let ix = s.indices(0x10000)?;
            let vals = self.host(|h| {
                (0..ix.slicelength)
                    .map(|k| self.flat.peek(h, (ix.start + k as isize * ix.step) as u16))
                    .collect::<Vec<u8>>()
            })?;
            return Ok(pyo3::types::PyList::new(py, vals)?.into_any().unbind());
        }
        let a = Self::index(key.extract()?);
        Ok(self
            .host(|h| self.flat.peek(h, a))?
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(s) = key.cast::<PySlice>() {
            let ix = s.indices(0x10000)?;
            let vals = octets(value)?;
            return self.host(|h| {
                for (k, v) in vals.into_iter().take(ix.slicelength).enumerate() {
                    self.flat
                        .poke(h, (ix.start + k as isize * ix.step) as u16, v);
                }
            });
        }
        let (a, v) = (Self::index(key.extract()?), byte(value.extract()?)?);
        self.host(|h| self.flat.poke(h, a, v))
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let all = PySlice::full(py);
        let vals = self.__getitem__(py, all.as_any())?;
        Ok(vals.bind(py).try_iter()?.into_any().unbind())
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let ram = slf.get().flat.ram_cells().as_ptr() as *mut c_void;
        // SAFETY: the RAM is a 65536-byte `Cell<u8>` box owned by `slf`, which the view keeps alive.
        if unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), ram, 0x10000, 0, flags) } == -1 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    /// Occurrences of byte `v` in RAM.
    fn count(&self, v: i64) -> usize {
        self.flat
            .ram_cells()
            .iter()
            .filter(|c| c.get() as i64 == v)
            .count()
    }

    /// Copy `data` into RAM at `start`, bypassing watches (``ObservableMemory.write``).
    fn write(&self, start: i64, data: &Bound<'_, PyAny>) -> PyResult<()> {
        self.owner.check()?;
        self.store(Self::index(start), &octets(data)?);
        Ok(())
    }

    /// Map page `n` to a read-only 4096-byte `image`, or back to RAM with None.
    #[pyo3(signature = (n, image=None))]
    fn set_page(&self, n: u8, image: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.owner.check()?;
        let image = image.map(octets).transpose()?;
        if n > 15 || image.as_ref().is_some_and(|i| i.len() != 0x1000) {
            return Err(PyValueError::new_err("page 0-15 with a 4096-byte image"));
        }
        self.flat.set_page(n, image.as_deref());
        Ok(())
    }

    /// Whether page `n` reads from an overlay image.
    fn page_mapped(&self, n: u8) -> bool {
        self.flat.page_mapped(n)
    }

    /// The half-open address range `(lo, hi)` mapped as I/O, None when none is: reads and
    /// writes there go to the read/write hooks and the raster model answers there.
    #[getter]
    fn get_io(&self) -> Option<(u32, u32)> {
        let blocks = self.flat.io() as u32;
        (blocks != 0).then(|| {
            let lo = blocks.trailing_zeros();
            (lo << 12, (32 - blocks.leading_zeros()) << 12)
        })
    }

    /// Map `(lo, hi)`, aligned to 4096 bytes, as I/O; None unmaps.
    #[setter]
    fn set_io(&self, span: Option<(u32, u32)>) -> PyResult<()> {
        self.owner.check()?;
        let blocks = match span {
            None => 0,
            Some((lo, hi)) if lo < hi && hi <= 0x10000 && (lo | hi) & 0xFFF == 0 => {
                ((1u32 << (hi >> 12)) - (1u32 << (lo >> 12))) as u16
            }
            Some((lo, hi)) => {
                return Err(PyValueError::new_err(format!(
                    "I/O range ${lo:X}-${hi:X} is not a non-empty 4 KiB-aligned range of 64 KiB"
                )))
            }
        };
        self.flat.set_io(blocks);
        Ok(())
    }

    /// `(counter, control, high_bit, cycles_per_line, lines)` of the raster model, or None.
    #[getter]
    fn get_raster(&self) -> Option<(u16, u16, u8, u32, u32)> {
        self.flat
            .raster()
            .map(|m| (m.counter, m.control, m.high_bit, m.cycles_per_line, m.lines))
    }

    /// Model a beam counter at the cycle count: while its block is mapped I/O, `counter`
    /// reads `cycles // cycles_per_line % lines` (low byte) and bit `high_bit` of `control`
    /// its bit 8. Give every argument, or none to disable.
    #[pyo3(signature = (counter=None, control=None, high_bit=None, cycles_per_line=None, lines=None))]
    fn raster_model(
        &self,
        counter: Option<u16>,
        control: Option<u16>,
        high_bit: Option<u8>,
        cycles_per_line: Option<u32>,
        lines: Option<u32>,
    ) -> PyResult<()> {
        self.owner.check()?;
        let model = match (counter, control, high_bit, cycles_per_line, lines) {
            (None, None, None, None, None) => None,
            (Some(counter), Some(control), Some(high_bit), Some(cpl), Some(lines))
                if high_bit < 8 && cpl > 0 && lines > 0 =>
            {
                Some(Raster {
                    counter,
                    control,
                    high_bit,
                    cycles_per_line: cpl,
                    lines,
                })
            }
            _ => {
                return Err(PyValueError::new_err(
                    "raster_model takes all of counter, control, high_bit < 8, \
                     cycles_per_line > 0 and lines > 0, or none",
                ))
            }
        };
        self.flat.set_raster(model);
        Ok(())
    }

    /// ``(watches, read, write, on_load, on_store)``: the watched and observed addresses
    /// (``FlatMemory::save_watches``), the read and write callbacks by address and the data
    /// access observers, for another extension to drive this memory with
    /// (``jennings_machine::hooks::Subs::from_py``); None when nothing is watched or observed.
    fn hooks<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.owner.check()?;
        if !self.flat.watched() {
            return Ok(None);
        }
        self.subs(py).to_py(py, &self.flat).map(Some)
    }

    /// Address of the most recent data LOAD by the CPU; None before the first.
    #[getter]
    fn last_load(&self) -> Option<u16> {
        self.flat.last_load()
    }

    /// Call `cb(addr)` on each read of `addrs`; a non-None result substitutes the value.
    fn subscribe_to_read(
        &self,
        py: Python<'_>,
        addrs_: &Bound<'_, PyAny>,
        cb: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.subscribe(py, addrs(addrs_)?, cb, true)
    }

    /// Call `cb(addr, value)` on each write of `addrs`; a non-None result is stored instead.
    fn subscribe_to_write(
        &self,
        py: Python<'_>,
        addrs_: &Bound<'_, PyAny>,
        cb: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.subscribe(py, addrs(addrs_)?, cb, false)
    }

    /// Route the CPU's data LOAD/STORE (never fetch; stack only with ``stack=True``) per byte to callbacks.
    ///
    /// ``on_read(addr)`` after a load, ``on_write(addr, value)`` with the instruction's
    /// value after a store. ``reads``/``writes`` limit them to those addresses
    /// (default: all): an iterable of addresses and/or ``range`` objects, or a
    /// ``range``; a unit-step ``range`` costs the same at any length. ``stack=True``
    /// also reports the page-1 accesses of PHA/PHP/PLA/PLP. Replaces any previous observers; both None clears them.
    #[pyo3(signature = (on_read=None, on_write=None, reads=None, writes=None, stack=false))]
    fn observe_data_access(
        &self,
        py: Python<'_>,
        on_read: Option<Py<PyAny>>,
        on_write: Option<Py<PyAny>>,
        reads: Option<&Bound<'_, PyAny>>,
        writes: Option<&Bound<'_, PyAny>>,
        stack: bool,
    ) -> PyResult<()> {
        self.owner.check()?;
        let pick = |on: bool, set: Option<&Bound<'_, PyAny>>| match (on, set) {
            (false, _) => Ok(Vec::new()),
            (true, None) => Ok(vec![(0, 0x10000)]),
            (true, Some(s)) => spans(s),
        };
        let (rs, ws) = (
            pick(on_read.is_some(), reads)?,
            pick(on_write.is_some(), writes)?,
        );
        self.flat.observe_stack(stack);
        self.flat.observe_loads(rs);
        self.flat.observe_stores(ws);
        let s = self.subs(py);
        let _old = (
            std::mem::replace(&mut s.on_load, on_read),
            std::mem::replace(&mut s.on_store, on_write),
        );
        Ok(())
    }

    /// A 16-byte digest of the RAM at ``spans`` (default all): addresses and/or ``range``
    /// objects, or a ``range``, taken in order; equal RAM there gives an equal digest.
    #[pyo3(signature = (spans_=None))]
    fn digest<'py>(
        &self,
        py: Python<'py>,
        spans_: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.owner.check()?;
        let sp = spans_.map_or(Ok(vec![(0, 0x10000)]), spans)?;
        Ok(PyBytes::new(py, &self.flat.digest(sp).to_le_bytes()))
    }
}

impl Memory {
    fn store(&self, start: u16, data: &[u8]) {
        for (k, &b) in data.iter().enumerate() {
            self.flat.set_ram(start.wrapping_add(k as u16), b);
        }
    }

    fn subscribe(
        &self,
        py: Python<'_>,
        addrs: Vec<u16>,
        cb: Bound<'_, PyAny>,
        read: bool,
    ) -> PyResult<()> {
        self.owner.check()?;
        for a in addrs {
            let mut seen = false;
            for c in self.callbacks(py, a, read) {
                if cb.eq(c.bind(py))? {
                    seen = true;
                    break;
                }
            }
            if !seen {
                let s = self.subs(py);
                if read { &mut s.read } else { &mut s.write }
                    .entry(a)
                    .or_default()
                    .push(cb.clone().unbind());
            }
            if read {
                self.flat.watch_read(a, true);
            } else {
                self.flat.watch_write(a, true);
            }
        }
        Ok(())
    }
}

impl Subscribers for Memory {
    fn subs(&self, py: Python<'_>) -> &Subs {
        Memory::subs(self, py)
    }

    fn note(&self, addr: u16, write: bool) {
        self.hit
            .store((write as u32) << 16 | addr as u32, Ordering::Relaxed);
    }
}

/// The memory bus plus where callbacks find the instruction-start registers, the access in
/// progress and the line changes they ask for.
struct PyBus<'a, 'h> {
    inner: FlatBus<'h, PyHooks<'a>>,
    hot: &'h Hot,
}

impl Bus for PyBus<'_, '_> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.inner.read(addr)
    }
    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.inner.write(addr, v)
    }
    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }
    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.inner.load(addr)
    }
    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.inner.store(addr, v)
    }
    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.inner.stack_read(addr)
    }
    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.inner.stack_write(addr, v)
    }

    const HOST_LINES: bool = true;

    #[inline(always)]
    fn host_lines(&mut self, cpu: &mut Cpu) {
        if self.hot.pending_any.load(Ordering::Relaxed) {
            self.hot.apply(cpu);
        }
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
    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        self.inner.sync(cpu);
        self.hot
            .live
            .store(cpu as *const Cpu as *mut Cpu, Ordering::Relaxed);
    }
}

/// `*const Core` the detached closure may carry (the claim keeps it exclusive).
#[derive(Clone, Copy)]
struct CorePtr(*const Core);
// SAFETY: the pointee is Sync and outlives the detached run, which the caller joins.
unsafe impl Send for CorePtr {}

/// Native 6510 core over a :class:`NativeMemory` (wrapped by ``jennings.devices.mpu6502.MPU``).
/// A core's per-instruction state, on cache lines of its own so cores in parallel
/// threads never share one.
#[repr(align(128))]
struct Hot {
    cpu: UnsafeCell<Cpu>,
    /// The registers at the driver's start, read by callbacks before its first instruction.
    snap: UnsafeCell<Cpu>,
    /// While a driver runs: the instruction-start registers (`snap`, then `cpu`).
    live: AtomicPtr<Cpu>,
    stop: AtomicBool,
    /// Line changes callbacks asked for, applied after their instruction.
    pending: UnsafeCell<Vec<LineOp>>,
    pending_any: AtomicBool,
}

impl Hot {
    /// Apply the line changes callbacks asked for to `cpu`.
    #[cold]
    #[inline(never)]
    fn apply(&self, cpu: &mut Cpu) {
        self.pending_any.store(false, Ordering::Relaxed);
        // SAFETY: only the claiming thread, between callbacks, touches `pending`.
        for op in unsafe { (*self.pending.get()).drain(..) } {
            match op {
                LineOp::Irq(src, on, at) => cpu.lines.set_irq(src, on, at),
                LineOp::Nmi(on, at) => cpu.lines.set_nmi(on, at),
                LineOp::So => cpu.so(),
            }
        }
    }
}

/// Native 6510 core over a :class:`NativeMemory` (wrapped by ``jennings.devices.mpu6502.MPU``).
#[pyclass(module = "jennings._core", name = "Core", frozen)]
pub struct Core {
    hot: Box<Hot>,
    mem: Py<Memory>,
    irq_due: AtomicU64,
    owner: Owner,
    last: Mutex<Option<Last>>,
}

/// Why the last driver run stopped: reason, PC, the hit's address and value, cycle count.
type Last = (&'static str, u16, Option<u16>, Option<u8>, u64);

/// The [`Last`] of a run that stopped for `s` with `cpu` as it left it and `b`'s hit.
fn last(s: Stop, cpu: &Cpu, b: Option<&Breaks>) -> Last {
    match (s, b.and_then(Breaks::hit)) {
        (Stop::Pc | Stop::Read | Stop::Write, Some(h)) => {
            (reason(s), h.pc, Some(h.addr), Some(h.value), h.cycle)
        }
        _ => (reason(s), cpu.pc, None, None, cpu.cycles),
    }
}

// SAFETY: as for `Memory`: GIL plus the `owner` claim serialise all access.
unsafe impl Sync for Core {}

impl Core {
    /// Registers as Python may see them: the instruction-start snapshot while running.
    fn regs(&self) -> PyResult<&Cpu> {
        self.owner.check()?;
        // SAFETY: while this thread runs a driver `live` is valid and unwritten (`Bus::sync`)
        // whenever Python runs; else `cpu` is idle.
        Ok(unsafe {
            &*if self.owner.here() {
                self.hot.live.load(Ordering::Relaxed)
            } else {
                self.hot.cpu.get()
            }
        })
    }

    /// The bus cycle of the access in progress, counted from its instruction's first; None
    /// outside a callback.
    fn offset(&self) -> PyResult<Option<u32>> {
        let cpu = self.regs()?;
        if !self.owner.here() {
            return Ok(None);
        }
        let mem = self.mem.get();
        let hit = mem.hit.load(Ordering::Relaxed);
        Ok(Some(access_offset(cpu, hit as u16, hit >> 16 != 0, |a| {
            mem.flat.fetched(a)
        })))
    }

    /// Apply `op` to the lines: now if the core is idle, else after the instruction in
    /// progress, stamped with the cycle of the access in progress.
    fn line(&self, op: impl FnOnce(u64) -> LineOp) -> PyResult<()> {
        self.owner.check()?;
        if self.owner.here() {
            let at = self.regs()?.cycles + self.offset()?.unwrap_or(0) as u64;
            // SAFETY: the claiming thread inside a callback; the bus drains it between them.
            unsafe { (*self.hot.pending.get()).push(op(at)) };
            self.hot.pending_any.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let cpu = self.regs_mut()?;
        match op(cpu.cycles) {
            LineOp::Irq(src, on, at) => cpu.lines.set_irq(src, on, at),
            LineOp::Nmi(on, at) => cpu.lines.set_nmi(on, at),
            LineOp::So => cpu.so(),
        }
        Ok(())
    }

    #[allow(clippy::mut_from_ref)]
    fn regs_mut(&self) -> PyResult<&mut Cpu> {
        self.owner.check()?;
        if self.owner.here() {
            return Err(PyRuntimeError::new_err(
                "registers are read-only while the core runs",
            ));
        }
        // SAFETY: idle core, GIL held.
        Ok(unsafe { &mut *self.hot.cpu.get() })
    }

    /// Run `f` on the claimed core and bus, detached from the interpreter if `detach`.
    fn drive<R: Send>(
        &self,
        py: Python<'_>,
        detach: bool,
        f: impl FnOnce(&mut Cpu, &mut PyBus, &AtomicBool) -> R + Send,
    ) -> PyResult<R> {
        let mem = self.mem.get();
        let _c = self.owner.claim()?;
        let _m = mem.owner.claim()?;
        self.hot.stop.store(false, Ordering::Relaxed);
        let _scope = Entered::new(&self.hot.stop);
        let me = CorePtr(self);
        let run = move || {
            let me = me;
            // SAFETY: claimed above; the claim guards are dropped only after this returns.
            let core = unsafe { &*me.0 };
            let cpu = unsafe { &mut *core.hot.cpu.get() };
            // SAFETY: claimed; `snap` is read only through `live` by this thread's callbacks.
            unsafe {
                *core.hot.snap.get() = cpu.clone();
                core.hot.live.store(core.hot.snap.get(), Ordering::Relaxed);
            }
            let mem = core.mem.get();
            let mut hooks = PyHooks::new(mem, Some(&core.hot.stop));
            let r = {
                let mut bus = PyBus {
                    inner: mem.flat.bus(&mut hooks),
                    hot: &core.hot,
                };
                f(cpu, &mut bus, &core.hot.stop)
            };
            mem.flat.set_now(cpu.cycles);
            (r, hooks.take_err())
        };
        let (r, err) = if detach { py.detach(run) } else { run() };
        err.map_or(Ok(r), Err)
    }
}

/// Bind `$b` to `$bus`, wrapped in [`Accesses::remapped`] when `$rm` is a remap, for `$body`.
macro_rules! remapped {
    ($bus:ident, $rm:expr, |$b:ident| $body:expr) => {
        match $rm {
            Some(r) => {
                let mut w = Accesses::remapped($bus, r);
                let $b = &mut w;
                $body
            }
            None => {
                let $b = $bus;
                $body
            }
        }
    };
}

/// The error of a driver that needs plain memory.
fn plain() -> PyErr {
    PyValueError::new_err("this needs a memory with nothing mapped, watched or observed")
}

fn reason(s: Stop) -> &'static str {
    match s {
        Stop::Cycles => "cycles",
        Stop::Pc => "pc",
        Stop::Read => "read",
        Stop::Write => "write",
        Stop::Steps => "steps",
        Stop::Sp => "sp",
        Stop::Left => "left",
        Stop::Jam => "jam",
        Stop::Stopped => "stop",
        Stop::Idle => "idle",
        Stop::Irq => "irq",
    }
}

/// Columns of a [`Trace`] as little-endian byte strings: `(pc, cycles, [a, x, y, sp, p])`.
type Columns<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Option<[Bound<'py, PyBytes>; 5]>,
);

fn little_endian<'py, T: Copy, const N: usize>(
    py: Python<'py>,
    values: &[T],
    encode: fn(T) -> [u8; N],
) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, values.len() * N, |out| {
        for (dst, &value) in out.as_chunks_mut::<N>().0.iter_mut().zip(values) {
            *dst = encode(value);
        }
        Ok(())
    })
}

fn columns<'py>(py: Python<'py>, t: Trace) -> PyResult<Columns<'py>> {
    let pc = little_endian(py, &t.pc, u16::to_le_bytes)?;
    let cycles = little_endian(py, &t.cycles, u64::to_le_bytes)?;
    let regs = t
        .regs
        .then(|| [&t.a, &t.x, &t.y, &t.sp, &t.p].map(|c| PyBytes::new(py, c)));
    Ok((pc, cycles, regs))
}

/// A half-open span of the address space, checked.
fn span(lo: u32, hi: u32) -> PyResult<(u32, u32)> {
    if lo > hi || hi > 0x10000 {
        return Err(PyValueError::new_err(
            "a span needs 0 <= lo <= hi <= 0x10000",
        ));
    }
    Ok((lo, hi))
}

/// Execute breakpoints and watchpoints for the drivers (`jennings_core::Breaks`).
///
/// ``Breakpoints(execute=(), ranges=())``: stop before executing an address in ``execute``
/// or in a half-open ``(lo, hi)`` of ``ranges``; :meth:`watch` adds watchpoints, which stop
/// after the instruction whose access meets them.
#[pyclass(module = "jennings._core", name = "Breakpoints", frozen)]
pub struct PyBreaks(Mutex<Breaks>);

impl PyBreaks {
    fn lock(&self) -> std::sync::MutexGuard<'_, Breaks> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A copy for one run, with no hit recorded.
    fn for_run(&self) -> Breaks {
        let b = self.lock().clone();
        b.clear_hit();
        b
    }

    /// Keep `run`'s hit, if it recorded one.
    fn after(&self, run: &Breaks) {
        if let Some(h) = run.hit() {
            self.lock().record(h);
        }
    }
}

/// A watchpoint as Python sees it: lo, hi, read, write, value, mask, unequal, changed.
type WatchRow = (u16, u32, bool, bool, u8, u8, bool, bool);

fn hit_tuple(h: Hit) -> (u16, u16, u8, bool, u64) {
    (h.pc, h.addr, h.value, h.write, h.cycle)
}

#[pymethods]
impl PyBreaks {
    #[new]
    #[pyo3(signature = (execute=None, ranges=None))]
    fn new(execute: Option<&Bound<'_, PyAny>>, ranges: Option<Vec<(u32, u32)>>) -> PyResult<Self> {
        let mut b = Breaks::default();
        for a in execute.map(addrs).transpose()?.unwrap_or_default() {
            b.exec_at(a);
        }
        for (lo, hi) in ranges.unwrap_or_default() {
            let (lo, hi) = span(lo, hi)?;
            b.exec_range(lo, hi);
        }
        Ok(PyBreaks(Mutex::new(b)))
    }

    /// Stop before executing the instruction at ``pc``.
    fn execute(&self, pc: i64) {
        self.lock().exec_at(Memory::index(pc))
    }

    /// Stop before executing any instruction in ``lo..hi``.
    fn execute_range(&self, lo: u32, hi: u32) -> PyResult<()> {
        let (lo, hi) = span(lo, hi)?;
        self.lock().exec_range(lo, hi);
        Ok(())
    }

    /// Stop after an instruction that reads (``read``) or writes (``write``) ``lo..hi``
    /// (``hi`` defaults to ``lo + 1``) a byte ``v`` with ``v & mask == value & mask`` (any byte
    /// when ``value`` is None), or differing with ``unequal``; with ``changed``, a write must
    /// also change the byte.
    #[pyo3(signature = (lo, hi=None, read=false, write=false, value=None, mask=0xFF, unequal=false, changed=false))]
    #[allow(clippy::too_many_arguments)]
    fn watch(
        &self,
        lo: u32,
        hi: Option<u32>,
        read: bool,
        write: bool,
        value: Option<u8>,
        mask: u8,
        unequal: bool,
        changed: bool,
    ) -> PyResult<()> {
        let (lo, hi) = span(lo, hi.unwrap_or(lo + 1))?;
        if lo == hi || !(read || write) {
            return Err(PyValueError::new_err(
                "a watchpoint needs read or write and a nonempty span",
            ));
        }
        let cond = Cond {
            mask: if value.is_some() { mask } else { 0 },
            value: value.unwrap_or(0),
            unequal,
            changed,
        };
        self.lock().watch(Watch {
            lo: lo as u16,
            hi,
            read,
            write,
            cond,
        });
        Ok(())
    }

    /// The watchpoints as ``(lo, hi, read, write, value, mask, unequal, changed)``.
    #[getter]
    fn watches(&self) -> Vec<WatchRow> {
        self.lock()
            .watches()
            .iter()
            .map(|w| {
                let c = w.cond;
                (
                    w.lo, w.hi, w.read, w.write, c.value, c.mask, c.unequal, c.changed,
                )
            })
            .collect()
    }

    /// The last hit of a run: ``(pc, addr, value, write, cycle)``, else None.
    #[getter]
    fn hit(&self) -> Option<(u16, u16, u8, bool, u64)> {
        self.lock().hit().map(hit_tuple)
    }

    /// Forget the last hit.
    fn clear_hit(&self) {
        self.lock().clear_hit()
    }
}

/// Bind `$b` to `$bus`, wrapped in a [`WatchBus`] over `$w` when it is some, for `$body`.
macro_rules! watched {
    ($bus:expr, $w:expr, |$b:ident| $body:expr) => {
        match $w {
            Some(w) => {
                let mut wb = WatchBus::new($bus, w);
                let $b = &mut wb;
                $body
            }
            None => {
                let $b = $bus;
                $body
            }
        }
    };
}

#[pymethods]
impl Core {
    #[new]
    fn new(mem: Py<Memory>) -> Self {
        Core {
            hot: Box::new(Hot {
                cpu: UnsafeCell::new(Cpu::new()),
                snap: UnsafeCell::new(Cpu::new()),
                live: AtomicPtr::new(std::ptr::null_mut()),
                stop: AtomicBool::new(false),
                pending: UnsafeCell::new(Vec::new()),
                pending_any: AtomicBool::new(false),
            }),
            mem,
            irq_due: AtomicU64::new(NO_IRQ),
            owner: Owner::default(),
            last: Mutex::new(None),
        }
    }

    /// Cycle count at which `run_until(irq_period=...)` takes its next IRQ; None to restart.
    #[getter]
    fn get_irq_due(&self) -> Option<u64> {
        Some(self.irq_due.load(Ordering::Relaxed)).filter(|&d| d != NO_IRQ)
    }

    #[setter]
    fn set_irq_due(&self, v: Option<u64>) -> PyResult<()> {
        self.owner.check()?;
        self.irq_due.store(v.unwrap_or(NO_IRQ), Ordering::Relaxed);
        Ok(())
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.mem)
    }

    #[getter]
    fn memory(&self, py: Python<'_>) -> Py<Memory> {
        self.mem.clone_ref(py)
    }

    #[getter]
    fn get_a(&self) -> PyResult<u8> {
        Ok(self.regs()?.a)
    }

    #[setter]
    fn set_a(&self, v: i64) -> PyResult<()> {
        self.regs_mut()?.a = v as u8;
        Ok(())
    }

    #[getter]
    fn get_x(&self) -> PyResult<u8> {
        Ok(self.regs()?.x)
    }

    #[setter]
    fn set_x(&self, v: i64) -> PyResult<()> {
        self.regs_mut()?.x = v as u8;
        Ok(())
    }

    #[getter]
    fn get_y(&self) -> PyResult<u8> {
        Ok(self.regs()?.y)
    }

    #[setter]
    fn set_y(&self, v: i64) -> PyResult<()> {
        self.regs_mut()?.y = v as u8;
        Ok(())
    }

    #[getter]
    fn get_sp(&self) -> PyResult<u8> {
        Ok(self.regs()?.sp)
    }

    #[setter]
    fn set_sp(&self, v: i64) -> PyResult<()> {
        self.regs_mut()?.sp = v as u8;
        Ok(())
    }

    #[getter]
    fn get_p(&self) -> PyResult<u8> {
        Ok(self.regs()?.p())
    }

    #[setter]
    fn set_p(&self, v: i64) -> PyResult<()> {
        self.regs_mut()?.set_p(v as u8);
        Ok(())
    }

    #[getter]
    fn get_pc(&self) -> PyResult<u16> {
        Ok(self.regs()?.pc)
    }

    #[setter]
    fn set_pc(&self, v: i64) -> PyResult<()> {
        self.regs_mut()?.pc = v as u16;
        Ok(())
    }

    #[getter]
    fn get_cycles(&self) -> PyResult<u64> {
        Ok(self.regs()?.cycles)
    }

    #[setter]
    fn set_cycles(&self, v: u64) -> PyResult<()> {
        self.regs_mut()?.cycles = v;
        self.mem.get().flat.set_now(v);
        Ok(())
    }

    /// Instructions executed since reset; a callback sees the count before its instruction.
    #[getter]
    fn get_steps(&self) -> PyResult<u64> {
        Ok(self.regs()?.steps)
    }

    #[setter]
    fn set_steps(&self, v: u64) -> PyResult<()> {
        self.regs_mut()?.steps = v;
        Ok(())
    }

    #[getter]
    fn get_jammed(&self) -> PyResult<bool> {
        Ok(self.regs()?.jammed)
    }

    #[setter]
    fn set_jammed(&self, v: bool) -> PyResult<()> {
        self.regs_mut()?.jammed = v;
        Ok(())
    }

    /// The constant ANE and LXA OR into A.
    #[getter]
    fn get_magic(&self) -> PyResult<u8> {
        Ok(self.regs()?.magic)
    }

    #[setter]
    fn set_magic(&self, v: u8) -> PyResult<()> {
        self.regs_mut()?.magic = v;
        Ok(())
    }

    /// Whether a JAM halts the CPU on it instead of skipping a byte.
    #[getter]
    fn get_jam_halts(&self) -> PyResult<bool> {
        Ok(self.regs()?.jam_halts)
    }

    #[setter]
    fn set_jam_halts(&self, v: bool) -> PyResult<()> {
        self.regs_mut()?.jam_halts = v;
        Ok(())
    }

    /// The PC of the last JAM executed since reset, else None.
    #[getter]
    fn jam_pc(&self) -> PyResult<Option<u16>> {
        Ok(self.regs()?.jam_pc)
    }

    /// The bus cycle of the access a callback is called for, counted from its instruction's
    /// first; None outside a callback.
    #[getter]
    fn access_offset(&self) -> PyResult<Option<u32>> {
        self.offset()
    }

    /// An SO falling edge: V is set (after the instruction in progress, from a callback).
    fn so(&self) -> PyResult<()> {
        self.line(|_| LineOp::So)
    }

    /// Hold IRQ low (`asserted`) or release it for `source` (0 to 31): the line is low while
    /// any source holds it.
    #[pyo3(signature = (asserted=true, source=0))]
    fn set_irq(&self, asserted: bool, source: u32) -> PyResult<()> {
        if source > 31 {
            return Err(PyValueError::new_err("an IRQ source is 0 to 31"));
        }
        self.line(|at| LineOp::Irq(1 << source, asserted, at))
    }

    /// Hold NMI low (`asserted`) or release it; the CPU takes each falling edge once.
    #[pyo3(signature = (asserted=true))]
    fn set_nmi(&self, asserted: bool) -> PyResult<()> {
        self.line(|at| LineOp::Nmi(asserted, at))
    }

    /// The IRQ sources holding the line low, one bit each.
    #[getter]
    fn irq_sources(&self) -> PyResult<u32> {
        Ok(self.regs()?.lines.irq)
    }

    /// Whether the host holds NMI low.
    #[getter]
    fn nmi_line(&self) -> PyResult<bool> {
        Ok(self.regs()?.lines.nmi)
    }

    /// Set by a watch callback to end the current run at the next instruction boundary.
    #[getter]
    fn get_stop(&self) -> bool {
        self.hot.stop.load(Ordering::Relaxed)
    }

    #[setter]
    fn set_stop(&self, v: bool) {
        self.hot.stop.store(v, Ordering::Relaxed)
    }

    /// The registers and memory as bytes (``Cpu::save_state`` then
    /// ``FlatMemory::save_state_with``), without the RAM unless ``ram``: for another extension
    /// to drive this core's state, the RAM through the memory's buffer; refused while it runs.
    #[pyo3(signature = (ram=true))]
    fn save_state<'py>(&self, py: Python<'py>, ram: bool) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = self.regs_mut()?.save_state();
        let mem = self.mem.get();
        mem.owner.check()?;
        out.extend(mem.flat.save_state_with(ram));
        Ok(PyBytes::new(py, &out))
    }

    /// Restore a :meth:`save_state`; the memory's watches and observers are kept.
    fn load_state(&self, state: &[u8]) -> PyResult<()> {
        let cpu = self.regs_mut()?;
        let mem = self.mem.get();
        mem.owner.check()?;
        if state.len() < CPU_STATE {
            return Err(PyValueError::new_err("a core state cut short"));
        }
        let (regs, rest) = state.split_at(CPU_STATE);
        let mut next = cpu.clone();
        next.load_state(regs).map_err(PyValueError::new_err)?;
        mem.flat.load_state(rest).map_err(PyValueError::new_err)?;
        *cpu = next;
        Ok(())
    }

    /// Everything a run reads that the core keeps: the registers (``Cpu::save_state``), the
    /// lines and chip settings (``Cpu::save_lines``), ``irq_due``, and the memory with its RAM
    /// (``FlatMemory::save_state``); refused while it runs.
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let cpu = self.regs_mut()?;
        let mem = self.mem.get();
        mem.owner.check()?;
        let mut out = cpu.save_state();
        out.extend(cpu.save_lines());
        out.extend(self.irq_due.load(Ordering::Relaxed).to_le_bytes());
        out.extend(mem.flat.save_state());
        Ok(PyBytes::new(py, &out))
    }

    /// Restore a :meth:`snapshot`; the memory's watches and observers are kept.
    fn restore(&self, state: &[u8]) -> PyResult<()> {
        let cpu = self.regs_mut()?;
        let mem = self.mem.get();
        mem.owner.check()?;
        let head = CPU_STATE + LINES_STATE + 8;
        if state.len() < head {
            return Err(PyValueError::new_err("a snapshot cut short"));
        }
        let mut next = cpu.clone();
        next.load_state(&state[..CPU_STATE])
            .map_err(PyValueError::new_err)?;
        next.load_lines(&state[CPU_STATE..CPU_STATE + LINES_STATE])
            .map_err(PyValueError::new_err)?;
        let due = u64::from_le_bytes(state[head - 8..head].try_into().expect("8"));
        mem.flat
            .load_state(&state[head..])
            .map_err(PyValueError::new_err)?;
        *cpu = next;
        self.irq_due.store(due, Ordering::Relaxed);
        Ok(())
    }

    /// Execute one instruction; cycles taken.
    fn step(&self, py: Python<'_>) -> PyResult<u32> {
        self.drive(py, false, |cpu, bus, _| cpu.step(bus))
    }

    /// Clear registers and cycles; PC from `pc`, else the reset vector.
    #[pyo3(signature = (pc=None))]
    fn reset(&self, py: Python<'_>, pc: Option<u16>) -> PyResult<()> {
        self.drive(py, false, |cpu, bus, _| cpu.reset(bus, pc))
    }

    /// Take an IRQ unless I is set; cycles taken.
    fn irq(&self, py: Python<'_>) -> PyResult<u32> {
        self.drive(py, false, |cpu, bus, _| cpu.irq(bus))
    }

    /// Take an NMI; cycles taken.
    fn nmi(&self, py: Python<'_>) -> PyResult<u32> {
        self.drive(py, false, |cpu, bus, _| cpu.nmi(bus))
    }

    /// Run with the GIL released until a condition holds; the reason as a string.
    ///
    /// `irq_period` takes an IRQ (dropped if masked) after the instruction that
    /// reaches `irq_due`, which then advances by the period and persists across runs.
    #[pyo3(signature = (max_cycles=None, breaks=None, sp_above=None, stop_on_jam=true, irq_period=None, trace=None, max_steps=None, stop_on_idle=false, stop_on_irq=false, remap=None, machine=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_until<'py>(
        &self,
        py: Python<'py>,
        max_cycles: Option<u64>,
        breaks: Option<&Bound<'py, PyBreaks>>,
        sp_above: Option<i32>,
        stop_on_jam: bool,
        irq_period: Option<u64>,
        trace: Option<bool>,
        max_steps: Option<u64>,
        stop_on_idle: bool,
        stop_on_irq: bool,
        remap: Option<&Bound<'py, PyRemap>>,
        machine: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(&'static str, Option<Columns<'py>>)> {
        if irq_period == Some(0) {
            return Err(PyValueError::new_err("irq_period must be positive"));
        }
        if machine.is_some() && remap.is_some() {
            return Err(PyValueError::new_err("a machine runs without a remap"));
        }
        let brk = breaks.map(|b| b.get().for_run());
        let due = &self.irq_due;
        let mut tr = trace.map(Trace::new);
        let rm = remap.map(|r| &r.get().0);
        let run = machine.and_then(|m| m.cast::<PyMachineRun>().ok());
        let devices = match (machine, run) {
            (_, Some(r)) => Some(r.get().devices().bind(py).clone()),
            (Some(m), None) => Some(m.cast::<PyMachine>()?.clone()),
            (None, None) => None,
        };
        let mut mach = match (run, &devices) {
            (Some(r), _) => Some(r.get().take()?),
            (None, Some(d)) => Some((d.get().fresh()?, false)),
            (None, None) => None,
        };
        let r = self.drive(py, true, |cpu, bus, stop| {
            let irq = irq_period.map(|period| Periodic {
                period,
                due: match due.load(Ordering::Relaxed) {
                    NO_IRQ => cpu.cycles + period,
                    d => d,
                },
            });
            let mut until = Until {
                sp_above,
                max_cycles,
                breaks: brk.as_ref(),
                max_steps,
                stop_on_jam,
                stop_on_idle,
                stop_on_irq,
                irq,
                trace: tr.as_mut(),
            };
            let watch = brk.as_ref().filter(|b| b.has_watches());
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            let r = match mach.as_mut() {
                Some((m, entered)) => {
                    let mut ram = RamBus::of(bus.inner.mem)?;
                    let mut dev = DevBus::new(&mut ram, m);
                    if !*entered {
                        dev.entry(cpu.cycles);
                        *entered = true;
                    }
                    Some(watched!(&mut dev, watch, |b| run_until(
                        cpu, b, &mut until, stopped
                    )))
                }
                None => Some(remapped!(bus, rm, |rb| watched!(rb, watch, |b| run_until(
                    cpu, b, &mut until, stopped
                )))),
            };
            if let Some(p) = until.irq {
                due.store(p.due, Ordering::Relaxed);
            }
            r.map(|s| last(s, cpu, brk.as_ref()))
        });
        if let (Some(run), Some((m, entered))) = (run, mach) {
            run.get().put(m, entered);
        }
        let r = r?;
        if let Some(d) = devices {
            d.get().failed()?;
        }
        let r = r.ok_or_else(plain)?;
        self.finish(r, breaks, brk.as_ref());
        Ok((r.0, tr.map(|t| columns(py, t)).transpose()?))
    }

    /// Why the last ``run_until`` or ``run_to_rts_until`` stopped: ``(reason, pc, addr, value,
    /// cycle)``; ``addr`` and ``value`` those of a breakpoint's hit, else None. None before
    /// the first.
    #[getter]
    fn last_stop(&self) -> Option<Last> {
        *self.last.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `vagrant_moses.cpu.run_to_rts`: call `pc` with `A = acc` until its RTS or the cap,
    /// `remap`'s instructions' accesses redirected.
    #[pyo3(signature = (pc, acc, max_cycles, remap=None))]
    fn run_to_rts<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<()> {
        let rm = remap.map(|r| &r.get().0);
        self.drive(py, true, move |cpu, bus, stop| {
            remapped!(bus, rm, |b| run_to_rts(
                cpu,
                b,
                pc,
                acc as u8,
                None,
                max_cycles,
                None,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
            ));
        })
    }

    /// As `run_to_rts`, recording one row per executed instruction (`regs`: A/X/Y/SP/P after it).
    fn run_to_rts_traced<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        regs: bool,
    ) -> PyResult<Columns<'py>> {
        let mut tr = Trace::new(regs);
        self.drive(py, true, |cpu, bus, stop| {
            run_to_rts(
                cpu,
                bus,
                pc,
                acc as u8,
                None,
                max_cycles,
                Some(&mut tr),
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            );
        })?;
        columns(py, tr)
    }

    /// As `run_to_rts_traced`, also returning every data access as a little-endian uint64
    /// `pc << 17 | write << 16 | addr` (`pc` the instruction's start), `remap`'s
    /// instructions' accesses redirected; with `bases` also each access's base
    /// (`jennings_core::Base`) as a little-endian uint16, else None.
    #[pyo3(signature = (pc, acc, max_cycles, remap=None, bases=false, machine=None))]
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn run_to_rts_accesses<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        remap: Option<&Bound<'py, PyRemap>>,
        bases: bool,
        machine: Option<&Bound<'py, PyMachine>>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Option<Bound<'py, PyBytes>>,
    )> {
        let mut tr = Trace::new(false);
        let rm = remap.map(|r| &r.get().0);
        let mut mach = machine.map(|m| m.get().fresh()).transpose()?;
        let got = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            macro_rules! go {
                ($b:expr) => {{
                    let mut acc_bus = if bases {
                        Accesses::with_bases($b, rm)
                    } else {
                        Accesses::new($b, rm)
                    };
                    let tr = Some(&mut tr);
                    run_to_rts(
                        cpu,
                        &mut acc_bus,
                        pc,
                        acc as u8,
                        None,
                        max_cycles,
                        tr,
                        stopped,
                    );
                    (acc_bus.log, acc_bus.bases)
                }};
            }
            match mach.as_mut() {
                Some(m) => {
                    let mut ram = RamBus::of(bus.inner.mem)?;
                    let mut dev = DevBus::new(&mut ram, m);
                    Some(go!(&mut dev))
                }
                None => Some(go!(bus)),
            }
        })?;
        if let Some(m) = machine {
            m.get().failed()?;
            if mach.as_ref().is_some_and(|f| f.refused) {
                return Err(PyValueError::new_err(
                    "a device wrote memory in leave without JN_WRITES_MEMORY",
                ));
            }
        }
        let (log, based) = got.ok_or_else(plain)?;
        let (pcs, cycles, _) = columns(py, tr)?;
        Ok((
            pcs,
            cycles,
            little_endian(py, &log, u64::to_le_bytes)?,
            bases
                .then(|| little_endian(py, &based, u16::to_le_bytes))
                .transpose()?,
        ))
    }

    /// `pysidtracker.emu.run_to_rts_until`: as `run_to_rts`, stopping at `breaks`; True on
    /// one of them.
    #[pyo3(signature = (pc, acc, breaks, max_cycles, remap=None))]
    fn run_to_rts_until<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        breaks: &Bound<'py, PyBreaks>,
        max_cycles: u64,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<bool> {
        let brk = breaks.get().for_run();
        let rm = remap.map(|r| &r.get().0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let watch = Some(&brk).filter(|b| b.has_watches());
            let s = remapped!(bus, rm, |rb| watched!(rb, watch, |b| run_to_rts(
                cpu,
                b,
                pc,
                acc as u8,
                Some(&brk),
                max_cycles,
                None,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
            )));
            last(s, cpu, Some(&brk))
        })?;
        self.finish(r, Some(breaks), Some(&brk));
        Ok(matches!(r.0, "pc" | "read" | "write"))
    }
}

impl Core {
    /// Keep `r` as the last stop and `run`'s hit in `breaks`.
    fn finish(&self, r: Last, breaks: Option<&Bound<'_, PyBreaks>>, run: Option<&Breaks>) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        if let (Some(b), Some(run)) = (breaks, run) {
            b.get().after(run);
        }
    }
}

/// Per-instruction address redirection for the drivers (`jennings_core::Remap`).
///
/// ``Remap({pc: table}, pointer_opcodes=())``: each ``table`` holds one int32 per address,
/// -1 accessed as it is, -2 reads 0, else the address the read takes its byte from; a
/// redirected write stores nothing. The page-zero pointer bytes of an instruction whose
/// opcode is in ``pointer_opcodes`` (``(zp,X)``: indexed by X) are accessed as they are.
#[pyclass(module = "jennings._core", name = "Remap", frozen)]
pub struct PyRemap(Remap);

#[pymethods]
impl PyRemap {
    #[new]
    #[pyo3(signature = (tables, pointer_opcodes=None))]
    fn new(
        py: Python<'_>,
        tables: HashMap<u16, Bound<'_, PyAny>>,
        pointer_opcodes: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let mut r = Remap::default();
        for (pc, t) in tables {
            let v = PyBuffer::<i32>::get(&t)?.to_vec(py)?;
            if v.len() != 0x10000 {
                return Err(PyValueError::new_err("a table has 65536 int32 entries"));
            }
            if v.iter().any(|&e| !(-2..0x10000).contains(&e)) {
                return Err(PyValueError::new_err("entries are -2, -1 or an address"));
            }
            r.insert(pc, &v);
        }
        r.set_pointer_opcodes(pointer_opcodes.unwrap_or_default());
        Ok(PyRemap(r))
    }
}

/// A cancellation scope for threads: each thread that `enter`s it has every drive it runs
/// asked to stop once `cancel` is called (from any thread), until it `leave`s.
#[pyclass(module = "jennings._core", name = "Cancel", frozen)]
pub struct PyCancel(Arc<Scope>);

#[pymethods]
impl PyCancel {
    #[new]
    fn new() -> Self {
        PyCancel(Arc::default())
    }

    /// Put this thread's drives under the scope.
    fn enter(&self) {
        SCOPE.with(|s| *s.borrow_mut() = Some(self.0.clone()));
    }

    /// Take this thread's drives from under any scope.
    fn leave(&self) {
        SCOPE.with(|s| *s.borrow_mut() = None);
    }

    /// Ask every drive of the threads under the scope to stop, now and from now on.
    fn cancel(&self) {
        self.0.raised.store(true, Ordering::Release);
        let running = self.0.running.lock().unwrap_or_else(|e| e.into_inner());
        for &at in running.iter() {
            // SAFETY: a registered flag belongs to a core whose drive is running; the drive
            // removes it, under this lock, before it returns.
            unsafe { &*(at as *const AtomicBool) }.store(true, Ordering::Relaxed);
        }
    }

    /// Whether `cancel` was called.
    #[getter]
    fn cancelled(&self) -> bool {
        self.0.raised.load(Ordering::Acquire)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Memory>()?;
    m.add_class::<Core>()?;
    m.add_class::<PyRemap>()?;
    m.add_class::<PyBreaks>()?;
    m.add_class::<PyCancel>()?;
    m.add_class::<PyMachine>()?;
    m.add_class::<PyMachineRun>()?;
    m.add_class::<machine::PyMem>()?;
    m.add_class::<machine::PyWires>()?;
    m.add_class::<system::PySystem>()?;
    Ok(())
}
