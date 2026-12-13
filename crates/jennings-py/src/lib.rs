//! `jennings._core`: the native 6510 core and memory for Python.
//!
//! State lives in `UnsafeCell`/`Cell`s behind frozen pyclasses. Every Python
//! entry point holds the GIL; a driver additionally claims its core and memory
//! for the running thread, so other threads are refused while it runs detached
//! and only the running thread's watch callbacks may touch them.

use std::cell::{RefCell, UnsafeCell};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

mod machine;

use jennings_core::kept::{follow_all, Cycle as KeptCycle, Routine, Unit as KeptUnit};
use jennings_core::DevBus;
use jennings_core::Raster;
use jennings_core::{
    cells_digest, cut_calls_given, fetch_calls, memo_orbit, memo_orbit_fibre, orbit, periods,
    run_to_rts, run_until, slot_calls, stored_calls, trajectory, value_calls, Access, Accesses,
    AddrSet, Bus, CellSpans, Census, Change, Check, Cpu, End, Fetches, FlatBus, FlatMemory, Given,
    Grain, Graph, Hooks, Learn, Opcodes, Periodic, Placed, RamBus, Remap, Segment, Slots, Stop,
    Stored, Trace, Until, Valued, BASE, CONST, MAX_FORKS, MAX_SEGMENTS, REG,
};
use machine::PyMachine;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyRange, PyRangeMethods, PySlice};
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

#[derive(Default)]
struct Subs {
    read: HashMap<u16, Vec<Py<PyAny>>>,
    write: HashMap<u16, Vec<Py<PyAny>>>,
    on_load: Option<Py<PyAny>>,
    on_store: Option<Py<PyAny>>,
}

/// 64 KiB banked memory for the native core (`jennings.memory.NativeMemory`).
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
        let s = self.subs(py);
        let map = if read { &s.read } else { &s.write };
        map.get(&addr)
            .map(|v| v.iter().map(|c| c.clone_ref(py)).collect())
            .unwrap_or_default()
    }

    fn host<R>(&self, f: impl FnOnce(&mut PyHooks) -> R) -> PyResult<R> {
        self.owner.check()?;
        let mut h = PyHooks::new(self, None);
        let r = f(&mut h);
        h.err.map_or(Ok(r), Err)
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

/// One byte per opcode from any buffer or iterable of ints.
fn table(obj: &Bound<'_, PyAny>) -> PyResult<[u8; 256]> {
    octets(obj)?
        .try_into()
        .map_err(|_| PyValueError::new_err("a table has one entry per opcode"))
}

fn addrs(it: &Bound<'_, PyAny>) -> PyResult<Vec<u16>> {
    it.try_iter()?
        .map(|a| a.and_then(|a| a.extract::<i64>()).map(Memory::index))
        .collect()
}

/// Half-open spans of a contiguous `range` (wrapped mod 64 KiB like [`Memory::index`]),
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
            // SAFETY: writable 64 KiB; `_shared` keeps the export (and its owner) alive and pinned.
            let flat = unsafe { FlatMemory::with_shared_ram(buf.buf_ptr() as *mut u8) };
            return Ok(Memory {
                flat,
                subs: UnsafeCell::default(),
                owner: Owner::default(),
                _shared: Some(buf),
            });
        }
        let m = Memory {
            flat: FlatMemory::new(),
            subs: UnsafeCell::default(),
            owner: Owner::default(),
            _shared: None,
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
        // SAFETY: the RAM is a 64 KiB `Cell<u8>` box owned by `slf`, which the view keeps alive.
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

    /// Map 4 KiB page `n` to a read-only 4096-byte `image`, or back to RAM with None.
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

    /// Map `(lo, hi)`, 4 KiB aligned, as I/O; None unmaps.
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

/// [`Hooks`] calling the Python callbacks; the first exception stops the run.
struct PyHooks<'a> {
    m: &'a Memory,
    stop: Option<&'a AtomicBool>,
    err: Option<PyErr>,
}

impl<'a> PyHooks<'a> {
    fn new(m: &'a Memory, stop: Option<&'a AtomicBool>) -> Self {
        PyHooks { m, stop, err: None }
    }

    fn fail(&mut self, e: PyErr) {
        self.err.get_or_insert(e);
        if let Some(s) = self.stop {
            s.store(true, Ordering::Relaxed);
        }
    }

    fn result(&mut self, py: Python<'_>, r: PyResult<Py<PyAny>>) -> Option<u8> {
        match r.and_then(|r| r.extract::<Option<i64>>(py)) {
            Ok(v) => v.map(|v| v as u8),
            Err(e) => {
                self.fail(e);
                None
            }
        }
    }
}

impl Hooks for PyHooks<'_> {
    fn read_hit(&mut self, _mem: &FlatMemory, addr: u16, _access: Access) -> Option<u8> {
        if self.err.is_some() {
            return None;
        }
        Python::attach(|py| {
            let mut out = None;
            for cb in self.m.callbacks(py, addr, true) {
                let r = cb.call1(py, (addr,));
                if let Some(v) = self.result(py, r) {
                    out = Some(v);
                }
                if self.err.is_some() {
                    break;
                }
            }
            out
        })
    }

    fn write_hit(&mut self, _mem: &FlatMemory, addr: u16, v: u8, _access: Access) -> u8 {
        if self.err.is_some() {
            return v;
        }
        Python::attach(|py| {
            let mut v = v;
            for cb in self.m.callbacks(py, addr, false) {
                let r = cb.call1(py, (addr, v));
                if let Some(x) = self.result(py, r) {
                    v = x;
                }
                if self.err.is_some() {
                    break;
                }
            }
            v
        })
    }

    fn observe_load(&mut self, _mem: &FlatMemory, addr: u16) {
        if self.err.is_none() {
            Python::attach(|py| {
                if let Some(cb) = self.m.subs(py).on_load.as_ref().map(|c| c.clone_ref(py)) {
                    let r = cb.call1(py, (addr,)).map(|_| ());
                    if let Err(e) = r {
                        self.fail(e);
                    }
                }
            })
        }
    }

    fn observe_store(&mut self, _mem: &FlatMemory, addr: u16, v: u8) {
        if self.err.is_none() {
            Python::attach(|py| {
                if let Some(cb) = self.m.subs(py).on_store.as_ref().map(|c| c.clone_ref(py)) {
                    let r = cb.call1(py, (addr, v)).map(|_| ());
                    if let Err(e) = r {
                        self.fail(e);
                    }
                }
            })
        }
    }
}

/// The memory bus plus where callbacks find the instruction-start registers.
struct PyBus<'a, 'h> {
    inner: FlatBus<'h, PyHooks<'a>>,
    live: &'h AtomicPtr<Cpu>,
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
        self.live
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
}

/// Native 6510 core over a :class:`NativeMemory` (wrapped by ``jennings.devices.mpu6502.MPU``).
#[pyclass(module = "jennings._core", name = "Core", frozen)]
pub struct Core {
    hot: Box<Hot>,
    mem: Py<Memory>,
    irq_due: AtomicU64,
    owner: Owner,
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
                    live: &core.hot.live,
                };
                f(cpu, &mut bus, &core.hot.stop)
            };
            mem.flat.set_now(cpu.cycles);
            (r, hooks.err)
        };
        let (r, err) = if detach { py.detach(run) } else { run() };
        err.map_or(Ok(r), Err)
    }
}

/// Bind `$b` to `$bus`, wrapped in [`Accesses::remapped`] when `$rm` is a remap, for `$body`.
/// Bind `$b` to a [`RamBus`] on `$bus`'s memory when it is plain, else to `$bus`, for `$body`.
macro_rules! on_ram {
    ($bus:ident, |$b:ident| $body:expr) => {
        match RamBus::of($bus.inner.mem) {
            Some(mut r) => {
                let $b = &mut r;
                $body
            }
            None => {
                let $b = $bus;
                $body
            }
        }
    };
}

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

/// `volatile` as an [`AddrSet`], with a machine less the addresses it answers: its inputs
/// are volatile only in the banks their parts answer in, which the bus tells.
fn volatile_of(
    volatile: Option<&Bound<'_, PyAny>>,
    machine: Option<&Bound<'_, PyMachine>>,
) -> PyResult<AddrSet> {
    let given = volatile.map_or(Ok(vec![]), spans)?;
    if let Some(m) = machine {
        return Ok(m.get().volatile_set(&given, false));
    }
    let mut vol = AddrSet::default();
    for (lo, hi) in given {
        vol.insert_range(lo, hi);
    }
    Ok(vol)
}

fn ending(e: End) -> &'static str {
    match e {
        End::Closed => "closed",
        End::Open => "open",
        End::Volatile => "volatile",
        End::Jam => "jam",
        End::Cycles => "cycles",
        End::Left => "left",
        End::Stopped => "stop",
    }
}

/// The members of `set` ascending, as little-endian uint64.
fn sorted<S: IntoIterator<Item = u64>>(set: S) -> Vec<u8> {
    let mut v: Vec<u64> = set.into_iter().collect();
    v.sort_unstable();
    le(&v)
}

fn le(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|k| k.to_le_bytes()).collect()
}

fn reason(s: Stop) -> &'static str {
    match s {
        Stop::Cycles => "cycles",
        Stop::Pc => "pc",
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

fn columns<'py>(py: Python<'py>, t: Trace) -> Columns<'py> {
    let pc: Vec<u8> = t.pc.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cycles: Vec<u8> = t.cycles.iter().flat_map(|v| v.to_le_bytes()).collect();
    let regs = t
        .regs
        .then(|| [&t.a, &t.x, &t.y, &t.sp, &t.p].map(|c| PyBytes::new(py, c)));
    (PyBytes::new(py, &pc), PyBytes::new(py, &cycles), regs)
}

fn pc_set(
    pcs: Option<&Bound<'_, PyAny>>,
    ranges: Option<Vec<(u32, u32)>>,
) -> PyResult<Option<AddrSet>> {
    let mut set = pcs
        .map(|p| addrs(p).map(|v| v.into_iter().collect::<AddrSet>()))
        .transpose()?;
    for (lo, hi) in ranges.unwrap_or_default() {
        if lo > hi || hi > 0x10000 {
            return Err(PyValueError::new_err(
                "stop_ranges need 0 <= lo <= hi <= 0x10000",
            ));
        }
        set.get_or_insert_with(AddrSet::default)
            .insert_range(lo, hi);
    }
    Ok(set)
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
            }),
            mem,
            irq_due: AtomicU64::new(NO_IRQ),
            owner: Owner::default(),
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

    /// Set by a watch callback to end the current run at the next instruction boundary.
    #[getter]
    fn get_stop(&self) -> bool {
        self.hot.stop.load(Ordering::Relaxed)
    }

    #[setter]
    fn set_stop(&self, v: bool) {
        self.hot.stop.store(v, Ordering::Relaxed)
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
    #[pyo3(signature = (max_cycles=None, stop_pcs=None, sp_above=None, stop_on_jam=true, irq_period=None, trace=None, stop_ranges=None, stop_on_idle=false, stop_on_irq=false, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_until<'py>(
        &self,
        py: Python<'py>,
        max_cycles: Option<u64>,
        stop_pcs: Option<&Bound<'_, PyAny>>,
        sp_above: Option<i32>,
        stop_on_jam: bool,
        irq_period: Option<u64>,
        trace: Option<bool>,
        stop_ranges: Option<Vec<(u32, u32)>>,
        stop_on_idle: bool,
        stop_on_irq: bool,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<(&'static str, Option<Columns<'py>>)> {
        if irq_period == Some(0) {
            return Err(PyValueError::new_err("irq_period must be positive"));
        }
        let pcs = pc_set(stop_pcs, stop_ranges)?;
        let due = &self.irq_due;
        let mut tr = trace.map(Trace::new);
        let rm = remap.map(|r| &r.get().0);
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
                stop_pcs: pcs.as_ref(),
                stop_on_jam,
                stop_on_idle,
                stop_on_irq,
                irq,
                trace: tr.as_mut(),
            };
            let r = remapped!(bus, rm, |b| run_until(cpu, b, &mut until, || {
                stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
            }));
            if let Some(p) = until.irq {
                due.store(p.due, Ordering::Relaxed);
            }
            reason(r)
        })?;
        Ok((r, tr.map(|t| columns(py, t))))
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
        Ok(columns(py, tr))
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
        let (pcs, cycles, _) = columns(py, tr);
        let bytes: Vec<u8> = log.iter().flat_map(|v| v.to_le_bytes()).collect();
        let based: Vec<u8> = based.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok((
            pcs,
            cycles,
            PyBytes::new(py, &bytes),
            bases.then(|| PyBytes::new(py, &based)),
        ))
    }

    /// `calls` calls of `pc` with `acc`, each as `run_to_rts` whatever ends it, and each
    /// fetch by an executed instruction of a cell of `mask` (64 KiB of 0/1) as an opcode or
    /// operand byte: `(stop, addr, value, operand, held)`, little-endian uint16 addresses, the
    /// values held then, whether each formed an address or transfer (`addressing` per opcode,
    /// operand bytes counted by `length`), call by call opcodes first; `held` 64 KiB of the
    /// cells' values left by their writes, the bytes it was given otherwise.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn fetch_calls<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        mask: &Bound<'py, PyAny>,
        held: &Bound<'py, PyAny>,
        length: &Bound<'py, PyAny>,
        addressing: &Bound<'py, PyAny>,
    ) -> PyResult<(
        &'static str,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let (mask, held) = (octets(mask)?, octets(held)?);
        if mask.len() != 0x10000 || held.len() != 0x10000 {
            return Err(PyValueError::new_err("mask and held are 64 KiB"));
        }
        let ops = Opcodes {
            length: table(length)?,
            addressing: table(addressing)?.map(|v| v != 0),
        };
        let cells = (0..=0xFFFFu16).filter(|&a| mask[a as usize] != 0).collect();
        let mut f = Fetches::new(held, cells, ops);
        let r = self.drive(py, true, |cpu, bus, stop| {
            fetch_calls(cpu, bus, pc, acc as u8, max_cycles, calls, &mut f, || {
                stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
            })
        })?;
        let addr: Vec<u8> = f.addr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let operand: Vec<u8> = f.operand.iter().map(|&k| k as u8).collect();
        Ok((
            reason(r),
            PyBytes::new(py, &addr),
            PyBytes::new(py, &f.value),
            PyBytes::new(py, &operand),
            PyBytes::new(py, &f.held),
        ))
    }

    /// The data accesses of the first call of each of the first `classes` classes of `census`,
    /// restored, each as `run_to_rts` whatever ends it: `(stop, accesses, counts)`, the
    /// accesses as `run_to_rts_accesses` gives them, call after call, and uint64 per call.
    fn class_accesses<'py>(
        &self,
        py: Python<'py>,
        census: &Bound<'py, PyCensus>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        classes: usize,
    ) -> PyResult<(&'static str, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let c = census.borrow();
        if classes > c.0.classes() {
            return Err(PyValueError::new_err("the census has fewer classes"));
        }
        let cen: &Census = &c.0;
        let (r, log, counts) = self.drive(py, true, |cpu, bus, stop| {
            let (mut log, mut counts, mut r) = (Vec::new(), Vec::<u64>::new(), Stop::Sp);
            for class in 0..classes {
                cen.restore(class, cpu, |a, v| bus.poke(a, v));
                let mut b = Accesses::new(bus, None);
                r = run_to_rts(cpu, &mut b, pc, acc as u8, None, max_cycles, None, || {
                    stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
                });
                counts.push(b.log.len() as u64);
                log.extend_from_slice(&b.log);
                if r != Stop::Sp {
                    break;
                }
            }
            (r, log, counts)
        })?;
        Ok((
            reason(r),
            PyBytes::new(py, &le(&log)),
            PyBytes::new(py, &le(&counts)),
        ))
    }

    /// `calls` calls of `pc` with `acc`, each as `run_to_rts` whatever ends it, each data
    /// access placed in its instruction by the per-opcode `accesses`, `indexes`, `wrap`
    /// (uint16 per opcode) and `points_x`, opcodes read from the 64 KiB `code`: `(stop, keys,
    /// pairs, open)`, ascending distinct little-endian uint64 slot keys `pc << 36 | store << 35
    /// | i << 32 | addr` and pair keys (the address replaced by `base << 16 | index`), and
    /// the PCs whose runs of accesses no fixed count splits, ascending. With `pairs_only` no
    /// slot keys; with `census`, the first call of each of its first `calls` classes, restored.
    #[pyo3(signature = (pc, acc, max_cycles, calls, code, accesses, indexes, wrap, points_x,
        pairs_only=false, census=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn slot_calls<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        code: &Bound<'py, PyAny>,
        accesses: &Bound<'py, PyAny>,
        indexes: &Bound<'py, PyAny>,
        wrap: Vec<u16>,
        points_x: &Bound<'py, PyAny>,
        pairs_only: bool,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<(
        &'static str,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<u16>,
    )> {
        let code = octets(code)?;
        if code.len() != 0x10000 {
            return Err(PyValueError::new_err("code is 64 KiB"));
        }
        let t = Slots {
            accesses: table(accesses)?,
            indexes: table(indexes)?.map(|v| v != 0),
            wrap: wrap
                .try_into()
                .map_err(|_| PyValueError::new_err("wrap has one entry per opcode"))?,
            points_x: table(points_x)?.map(|v| v != 0),
        };
        let mut placed = Placed {
            pairs_only,
            ..Placed::default()
        };
        let cen = census.map(|c| c.borrow());
        if cen.as_ref().is_some_and(|c| calls > c.0.classes()) {
            return Err(PyValueError::new_err("the census has fewer classes"));
        }
        let cen = cen.as_ref().map(|c| &c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let mut stopped =
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            let Some(cen) = cen else {
                return slot_calls(
                    cpu,
                    bus,
                    pc,
                    acc as u8,
                    max_cycles,
                    calls,
                    &code,
                    &t,
                    &mut placed,
                    stopped,
                );
            };
            let mut r = Stop::Sp;
            for class in 0..calls {
                cen.restore(class, cpu, |a, v| bus.poke(a, v));
                r = slot_calls(
                    cpu,
                    bus,
                    pc,
                    acc as u8,
                    max_cycles,
                    1,
                    &code,
                    &t,
                    &mut placed,
                    &mut stopped,
                );
                if r != Stop::Sp {
                    break;
                }
            }
            r
        })?;
        Ok((
            reason(r),
            PyBytes::new(py, &sorted(placed.keys)),
            PyBytes::new(py, &sorted(placed.pairs)),
            placed.open.into_iter().collect(),
        ))
    }

    /// `calls` more calls of `pc` with `acc` seen at once by `valued`'s observers
    /// (`jennings_core::value_calls`) and, where given, added to `census`, which must have run
    /// as many calls as `valued`: "sp" unless a call ended otherwise.
    #[pyo3(signature = (valued, pc, acc, max_cycles, calls, census=None))]
    #[allow(clippy::too_many_arguments)]
    fn value_calls<'py>(
        &self,
        py: Python<'py>,
        valued: &Bound<'py, PyValued>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<&'static str> {
        let mut v = valued.borrow_mut();
        let val: &mut Valued = &mut v.0;
        let mut cen = census.map(|c| c.borrow_mut());
        if cen.as_ref().is_some_and(|c| c.0.calls() != val.calls) {
            return Err(PyValueError::new_err(
                "the census ran other calls than the observers",
            ));
        }
        let cen: Option<&mut Census> = cen.as_mut().map(|c| &mut c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            on_ram!(bus, |b| value_calls(
                cpu, b, pc, acc as u8, max_cycles, calls, val, cen, stopped
            ))
        })?;
        Ok(reason(r))
    }

    /// `calls` more calls of `pc` with `acc` (each as `run_to_rts`), every value their writes
    /// store to a byte of `stored` added to it (`jennings_core::stored_calls`), and where given
    /// each added to `census`, which must have run as many calls as `stored`: "sp" unless a
    /// call ended otherwise; with a census, a call that does not return ends the run.
    #[pyo3(signature = (stored, pc, acc, max_cycles, calls, census=None))]
    #[allow(clippy::too_many_arguments)]
    fn stored_calls<'py>(
        &self,
        py: Python<'py>,
        stored: &Bound<'py, PyStored>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<&'static str> {
        let mut s = stored.borrow_mut();
        let st: &mut Stored = &mut s.0;
        let mut cen = census.map(|c| c.borrow_mut());
        if cen.as_ref().is_some_and(|c| c.0.calls() != st.calls) {
            return Err(PyValueError::new_err(
                "the census ran other calls than the observer",
            ));
        }
        let cen: Option<&mut Census> = cen.as_mut().map(|c| &mut c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            on_ram!(bus, |b| stored_calls(
                cpu, b, pc, acc as u8, max_cycles, calls, st, cen, stopped
            ))
        })?;
        Ok(reason(r))
    }

    /// Calls of `pc` with `acc` (each as `run_to_rts`) repeated until the state a call starts
    /// from (the 16-byte `digest` of RAM at `keep`, default all) was seen before, `limit` calls
    /// ran, or a call loads an address of `volatile`, jams, does not return within
    /// `max_cycles` or leaves its frame other than by its own RTS, that call included: `(end,
    /// states, accesses, edges)`, `end` one of "closed", "open", "volatile", "jam", "cycles",
    /// "left", "stop",
    /// `states` the distinct states, `accesses` the distinct keys of the calls' data accesses
    /// (as `run_to_rts_accesses` logs them, `remap` applied) and `edges` the distinct
    /// `pc << 16 | next` of consecutive instructions within a call, both ascending
    /// little-endian uint64. `cells`, locations (addresses, `REG` + a register index), are
    /// the state hashed in place of the RAM at `keep`.
    #[pyo3(signature = (pc, acc, max_cycles, limit, keep=None, volatile=None, remap=None, cells=None, machine=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn orbit<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        limit: usize,
        keep: Option<&Bound<'py, PyAny>>,
        volatile: Option<&Bound<'py, PyAny>>,
        remap: Option<&Bound<'py, PyRemap>>,
        cells: Option<Vec<u32>>,
        machine: Option<&Bound<'py, PyMachine>>,
    ) -> PyResult<(
        &'static str,
        usize,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let keep = keep.map_or(Ok(vec![(0, 0x10000)]), spans)?;
        let cells = cells.map(locations).transpose()?;
        let vol = volatile_of(volatile, machine)?;
        let rm = remap.map(|r| &r.get().0);
        let mut mach = machine.map(|m| m.get().fresh()).transpose()?;
        let o = self.drive(py, true, |cpu, bus, stop| {
            let flat = bus.inner.mem;
            if let Some(m) = mach.as_mut() {
                let mut ram = RamBus::of(flat)?;
                let mut dev = DevBus::new(&mut ram, m);
                return Some(orbit(
                    cpu,
                    &mut dev,
                    pc,
                    acc as u8,
                    max_cycles,
                    limit,
                    rm,
                    &vol,
                    |c, b| match &cells {
                        Some(cl) => cells_digest(c, b, &mut |b, a| b.peek(a), cl),
                        None => flat.digest(keep.iter().copied()),
                    },
                    || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
                ));
            }
            let plain = cells
                .as_deref()
                .filter(|_| flat.plain())
                .map(CellSpans::new);
            Some(on_ram!(bus, |b| orbit(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                limit,
                rm,
                &vol,
                |c, b| match (&plain, &cells) {
                    (Some(sp), _) => sp.digest(c, flat),
                    (None, Some(cl)) => cells_digest(c, b, &mut |b, a| b.peek(a), cl),
                    (None, None) => flat.digest(keep.iter().copied()),
                },
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            )))
        })?;
        if let Some(m) = machine {
            m.get().failed()?;
            if mach.as_ref().is_some_and(|f| f.refused) {
                return Err(PyValueError::new_err(
                    "a device wrote memory in leave without JN_WRITES_MEMORY",
                ));
            }
        }
        let o = o.ok_or_else(plain)?;
        Ok((
            ending(o.end),
            o.states,
            PyBytes::new(py, &le(&o.accesses)),
            PyBytes::new(py, &le(&o.edges)),
        ))
    }

    /// `orbit` without emulating what it has seen (`jennings_core::memo_orbit`): the calls
    /// are cut into units at `grain` (0 a whole call, 1 at subroutine entries and returns, 2
    /// also at backward branch targets, 3 also inside units that come to be many), each
    /// memoised on the registers and written memory it reads, and a repeated state is
    /// confirmed by comparing states. `(end, states, accesses, edges, stats)` as `orbit`
    /// gives them, `stats` a dict of `jennings_core::MemoStats`. The memory must have nothing
    /// mapped, watched or observed. `fibre`, addresses, sets those tracked cells apart
    /// (`jennings_core::memo_orbit_fibre`).
    #[pyo3(signature = (pc, acc, max_cycles, limit, keep=None, volatile=None, remap=None, cells=None, grain=3, fibre=None, machine=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn memo_orbit<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        limit: usize,
        keep: Option<&Bound<'py, PyAny>>,
        volatile: Option<&Bound<'py, PyAny>>,
        remap: Option<&Bound<'py, PyRemap>>,
        cells: Option<Vec<u32>>,
        grain: u8,
        fibre: Option<Vec<u16>>,
        machine: Option<&Bound<'py, PyMachine>>,
    ) -> PyResult<(
        &'static str,
        usize,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyDict>,
    )> {
        let grain = match grain {
            0 => Grain::Call,
            1 => Grain::Sub,
            2 => Grain::Loop,
            3 => Grain::Split,
            _ => return Err(PyValueError::new_err("grain is 0, 1, 2 or 3")),
        };
        let (mut kept, mut regs) = (AddrSet::default(), Vec::new());
        match cells.map(locations).transpose()? {
            Some(cl) => {
                for c in cl {
                    if c < REG {
                        kept.insert(c as u16);
                    } else if !regs.contains(&(c - REG)) {
                        regs.push(c - REG);
                    }
                }
            }
            None => {
                for (lo, hi) in keep.map_or(Ok(vec![(0, 0x10000)]), spans)? {
                    kept.insert_range(lo, hi);
                }
            }
        }
        let vol = volatile_of(volatile, machine)?;
        let rm = remap.map(|r| &r.get().0);
        let mut mach = machine.map(|m| m.get().fresh()).transpose()?;
        if mach.is_some() && fibre.as_deref().is_some_and(|f| !f.is_empty()) {
            return Err(PyValueError::new_err("a fibre is refused with a machine"));
        }
        let got = self.drive(py, true, |cpu, bus, stop| {
            let mut ram = RamBus::of(bus.inner.mem)?;
            let (ram, acc) = (&mut ram, acc as u8);
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            if let Some(m) = mach.as_mut() {
                let mut dev = DevBus::new(ram, m);
                return Some(memo_orbit(
                    cpu, &mut dev, pc, acc, max_cycles, limit, rm, &vol, &kept, &regs, grain,
                    stopped,
                ));
            }
            Some(match fibre.as_deref().unwrap_or_default() {
                [] => memo_orbit(
                    cpu, ram, pc, acc, max_cycles, limit, rm, &vol, &kept, &regs, grain, stopped,
                ),
                apart => memo_orbit_fibre(
                    cpu, ram, pc, acc, max_cycles, limit, rm, &vol, &kept, &regs, grain, apart,
                    stopped,
                ),
            })
        })?;
        if let Some(m) = machine {
            m.get().failed()?;
            if mach.as_ref().is_some_and(|f| f.refused) {
                return Err(PyValueError::new_err(
                    "a device wrote memory in leave without JN_WRITES_MEMORY",
                ));
            }
        }
        let Some((o, st)) = got else {
            return Err(plain());
        };
        let stats = PyDict::new(py);
        for (name, v) in [
            ("calls", st.calls),
            ("hits", st.hits),
            ("misses", st.misses),
            ("steps", st.steps),
            ("entries", st.entries),
            ("live", st.live),
            ("flushes", st.flushes),
            ("splits", st.splits),
            ("raw", st.raw),
            ("dropped", st.dropped),
            ("collisions", st.collisions),
            ("bytes", st.bytes),
            ("tape_period", st.tape_period),
            ("tape_from", st.tape_from),
            ("tape_calls", st.tape_calls),
            ("tape_known", st.tape_known),
            ("tape_learned", st.tape_learned),
            ("tape_failed", st.tape_failed),
            ("tape_limited", st.tape_limited),
            ("tape_passes", st.tape_passes),
            ("tape_retaped", st.tape_retaped),
            ("tape_lost", st.tape_lost),
            ("tape_bytes", st.tape_bytes),
        ] {
            stats.set_item(name, v)?;
        }
        stats.set_item("roots", st.roots)?;
        stats.set_item("fanout", st.fanout)?;
        if let Some(m) = mach {
            let dev = PyDict::new(py);
            dev.set_item("accesses", m.accesses)?;
            dev.set_item("reads", m.reads)?;
            dev.set_item("stolen", m.stolen)?;
            dev.set_item("units", st.device_units)?;
            dev.set_item("relevant", m.relevant())?;
            let entry: Vec<(u8, u8, u8, u8)> =
                st.entry.iter().map(|r| (r[0], r[1], r[2], r[3])).collect();
            dev.set_item("entry", entry)?;
            let driver: Vec<(u32, u32)> = m.driver.iter().map(|k| (k & 0xFFFF, k >> 16)).collect();
            dev.set_item("driver", driver)?;
            stats.set_item("devices", dev)?;
        }
        Ok((
            ending(o.end),
            o.states,
            PyBytes::new(py, &le(&o.accesses)),
            PyBytes::new(py, &le(&o.edges)),
            stats,
        ))
    }

    /// `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied), after `lead`
    /// calls of it, cut into segments where they arrive at a PC of `cuts`, runs reading a
    /// `free` `(segment, location)` made again with each of its `values`, and runs reading an
    /// address of a `driven` group with each of its `tuples` (`(group, bytes)`), those first
    /// seen where a run ends taken among them where `grow`, at most `forks` runs made again
    /// (0: `MAX_FORKS`) (`jennings_core::cut_calls`). A dict of `stop` ("sp" unless the last call run ended
    /// otherwise), `calls`, `odd` (None or `(call, segment, pc, fork)`), `forks`, per segment
    /// `starts`, `runs` and `cycles`, `entry` (a byte per location), little-endian uint64
    /// `feed` and `stores` (`segment << 32 | loc << 9 | varies << 8 | value`), uint32 `stored`
    /// (the runs storing each of `stores`), `accesses`, `edges`, `fork_accesses`, `fork_edges`
    /// (as `orbit` gives them), `arrivals` (`pc << 32 | n`), and lists `values`
    /// (`(location, value)`), `tuples` (`(group, bytes)`) and `differs` (`(segment, free,
    /// location)`).
    #[pyo3(signature = (pc, acc, max_cycles, calls, cuts, remap=None, lead=0, free=None, values=None, forks=0, driven=None, tuples=None, grow=false))]
    #[allow(clippy::too_many_arguments)]
    fn cut_calls<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        cuts: Vec<u16>,
        remap: Option<&Bound<'py, PyRemap>>,
        lead: usize,
        free: Option<Vec<(usize, u32)>>,
        values: Option<Vec<(u32, u8)>>,
        forks: u64,
        driven: Option<Vec<Vec<u16>>>,
        tuples: Option<Vec<(usize, Vec<u8>)>>,
        grow: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (free, values) = (free.unwrap_or_default(), values.unwrap_or_default());
        let (driven, tuples) = (driven.unwrap_or_default(), tuples.unwrap_or_default());
        locations(free.iter().map(|f| f.1).collect())?;
        locations(values.iter().map(|v| v.0).collect())?;
        let mut cells: Vec<u16> = driven.iter().flatten().copied().collect();
        cells.sort_unstable();
        let n = cells.len();
        cells.dedup();
        if cells.len() != n || driven.iter().any(|g| g.is_empty()) {
            return Err(PyValueError::new_err(
                "a driven group has addresses, none in another group",
            ));
        }
        if free
            .iter()
            .any(|f| cells.binary_search(&(f.1 as u16)).is_ok() && f.1 < REG)
        {
            return Err(PyValueError::new_err("a driven address is not free"));
        }
        if tuples
            .iter()
            .any(|(g, t)| driven.get(*g).is_none_or(|c| c.len() != t.len()))
        {
            return Err(PyValueError::new_err(
                "a tuple is of a driven group, a value per address",
            ));
        }
        if free.iter().any(|f| f.0 >= MAX_SEGMENTS) {
            return Err(PyValueError::new_err(
                "a segment is numbered below MAX_SEGMENTS",
            ));
        }
        let cuts: AddrSet = cuts.into_iter().collect();
        let rm = remap.map(|r| &r.get().0);
        let (cut, stop) = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| cut_calls_given(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                lead,
                calls,
                &cuts,
                Given {
                    free: &free,
                    values: &values,
                    driven: &driven,
                    tuples: &tuples,
                    grow,
                    forks,
                },
                rm,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        let key = |seg: usize, loc: u32, value: Option<u8>| {
            (seg as u64) << 32
                | (loc as u64) << 9
                | (value.is_none() as u64) << 8
                | value.unwrap_or(0) as u64
        };
        let segs = cut.segments.iter().enumerate();
        let feed: Vec<u64> = segs
            .clone()
            .flat_map(|(n, s)| s.feed.iter().map(move |f| key(n, f.loc, f.value)))
            .collect();
        let stores: Vec<u64> = segs
            .flat_map(|(n, s)| s.stores.iter().map(move |f| key(n, f.loc, f.value)))
            .collect();
        let stored = cut.segments.iter().flat_map(|s| &s.stores);
        let stored: Vec<u8> = stored.flat_map(|f| f.runs.to_le_bytes()).collect();
        let arrivals = cut.arrivals.iter();
        let arrivals: Vec<u64> = arrivals
            .map(|&(p, n)| (p as u64) << 32 | n as u64)
            .collect();
        let per = |f: fn(&Segment) -> u64| cut.segments.iter().map(f).collect::<Vec<u64>>();
        let differs = cut.differs.iter().map(|d| (d.segment, d.free, d.loc));
        let d = PyDict::new(py);
        d.set_item("stop", reason(stop))?;
        d.set_item("calls", cut.calls)?;
        d.set_item("odd", cut.odd.map(|o| (o.call, o.segment, o.pc, o.fork)))?;
        d.set_item("forks", cut.forks)?;
        d.set_item("starts", per(|s| s.pc as u64))?;
        d.set_item("runs", per(|s| s.runs as u64))?;
        d.set_item("cycles", per(|s| s.cycles))?;
        d.set_item("entry", PyBytes::new(py, &cut.entry))?;
        d.set_item("feed", PyBytes::new(py, &le(&feed)))?;
        d.set_item("stores", PyBytes::new(py, &le(&stores)))?;
        d.set_item("stored", PyBytes::new(py, &stored))?;
        d.set_item("accesses", PyBytes::new(py, &le(&cut.accesses)))?;
        d.set_item("edges", PyBytes::new(py, &le(&cut.edges)))?;
        d.set_item("fork_accesses", PyBytes::new(py, &le(&cut.fork_accesses)))?;
        d.set_item("fork_edges", PyBytes::new(py, &le(&cut.fork_edges)))?;
        d.set_item("arrivals", PyBytes::new(py, &le(&arrivals)))?;
        d.set_item("values", cut.values)?;
        let tuples = cut.tuples.iter();
        let tuples: Vec<_> = tuples.map(|(g, t)| (*g, PyBytes::new(py, t))).collect();
        d.set_item("tuples", tuples)?;
        d.set_item("differs", differs.collect::<Vec<_>>())?;
        Ok(d)
    }

    /// `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied), each preceded
    /// by the values of `cells` (locations as `orbit` takes them): `(stop, rows)`, `rows` one
    /// byte per cell per call and `stop` "sp" unless a call ended otherwise (it is the last).
    #[pyo3(signature = (pc, acc, max_cycles, calls, cells, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn trajectory<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        cells: Vec<u32>,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<(&'static str, Bound<'py, PyBytes>)> {
        let cells = locations(cells)?;
        let rm = remap.map(|r| &r.get().0);
        let mut out = Vec::new();
        let r = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| trajectory(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                calls,
                &cells,
                rm,
                |b, a| b.peek(a),
                &mut out,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        Ok((reason(r), PyBytes::new(py, &out)))
    }

    /// Add `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied) to
    /// `learner`; "sp" unless a call ended otherwise (it is the last). With a `census` of
    /// those calls from the state this core held at the learner's first call, only each
    /// class's first call runs, from its snapshot (`jennings_core::Learn::run_census`).
    #[pyo3(signature = (learner, pc, acc, max_cycles, calls, remap=None, census=None))]
    #[allow(clippy::too_many_arguments)]
    fn learn<'py>(
        &self,
        py: Python<'py>,
        learner: &Bound<'py, PyLearner>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Bound<'py, PyRemap>>,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<&'static str> {
        let rm = remap.map(|r| &r.get().0);
        let mut l = learner.borrow_mut();
        let eng: &mut Learn = &mut l.0;
        let cen = census.map(|c| c.borrow());
        if let Some(c) = &cen {
            if eng.calls() as usize + calls > c.0.calls() {
                return Err(PyValueError::new_err("the census ran fewer calls"));
            }
        }
        let cen = cen.as_ref().map(|c| &c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            on_ram!(bus, |b| match cen {
                Some(c) => eng.run_census(
                    cpu,
                    b,
                    c,
                    pc,
                    acc as u8,
                    max_cycles,
                    calls,
                    rm,
                    |b, a, v| b.poke(a, v),
                    stopped,
                ),
                None => eng.run(cpu, b, pc, acc as u8, max_cycles, calls, rm, stopped),
            })
        })?;
        Ok(reason(r))
    }

    /// Add `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied) to
    /// `census`; "sp" unless a call ended otherwise (it is the last).
    #[pyo3(signature = (census, pc, acc, max_cycles, calls, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn census<'py>(
        &self,
        py: Python<'py>,
        census: &Bound<'py, PyCensus>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<&'static str> {
        let rm = remap.map(|r| &r.get().0);
        let mut c = census.borrow_mut();
        let cen: &mut Census = &mut c.0;
        let r = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| cen.run(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                calls,
                rm,
                |b, a| b.peek(a),
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        Ok(reason(r))
    }

    /// Run `calls` more calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied) under
    /// the input check `check` (`jennings_core::Check`); "sp" unless the last ended otherwise.
    #[pyo3(signature = (check, pc, acc, max_cycles, calls, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn check_inputs<'py>(
        &self,
        py: Python<'py>,
        check: &Bound<'py, PyInputs>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<&'static str> {
        let rm = remap.map(|r| &r.get().0);
        let mut c = check.borrow_mut();
        let ch: &mut Check = &mut c.0;
        let r = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| ch.run(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                calls,
                rm,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        Ok(reason(r))
    }

    /// Set the registers and memory to the state the first call of `census` class `class`
    /// started from.
    fn restore(&self, py: Python<'_>, census: &Bound<'_, PyCensus>, class: usize) -> PyResult<()> {
        let c = census.borrow();
        if class >= c.0.classes() {
            return Err(PyValueError::new_err("the census has no such class"));
        }
        let cen: &Census = &c.0;
        self.drive(py, false, |cpu, bus, _| {
            cen.restore(class, cpu, |a, v| bus.poke(a, v))
        })
    }

    /// `pysidtracker.emu.run_to_rts_until`: as `run_to_rts`, True on entering `pcs`.
    #[pyo3(signature = (pc, acc, pcs, max_cycles, remap=None))]
    fn run_to_rts_until<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        pcs: &Bound<'_, PyAny>,
        max_cycles: u64,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<bool> {
        let set = pc_set(Some(pcs), None)?;
        let rm = remap.map(|r| &r.get().0);
        self.drive(py, true, move |cpu, bus, stop| {
            let r = remapped!(bus, rm, |b| run_to_rts(
                cpu,
                b,
                pc,
                acc as u8,
                set.as_ref(),
                max_cycles,
                None,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
            ));
            r == Stop::Pc
        })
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

/// Locations checked: addresses below `REG`, then `REG` + a register index below 16.
fn locations(cells: Vec<u32>) -> PyResult<Vec<u32>> {
    if cells.iter().any(|&c| c >= REG + 16) {
        return Err(PyValueError::new_err(
            "locations are addresses or REG + a register index",
        ));
    }
    Ok(cells)
}

/// The dependence of a call's state on the state before it, gathered by `Core.learn`
/// (`jennings_core::Learn`).
///
/// ``Learner(control, written, explicit=False, bits=False)``: ``control`` ``{pc: branches}``,
/// the branches each instruction is directly control dependent on; ``written`` the memory a
/// call may write (addresses and ``range``s), the rest taken as constant; ``explicit`` taints
/// by data alone, a load's value apart from its address, a data load of a constant at ``pc``
/// as ``CONST + pc``; ``bits`` tracks which bits of each source each bit depends on
/// (``Learn::with_bits``).
#[pyclass(module = "jennings._core", name = "Learner")]
pub struct PyLearner(Learn);

#[pymethods]
impl PyLearner {
    #[new]
    #[pyo3(signature = (control, written, explicit=false, bits=false))]
    fn new(
        control: HashMap<u16, Vec<u16>>,
        written: &Bound<'_, PyAny>,
        explicit: bool,
        bits: bool,
    ) -> PyResult<Self> {
        let mut w = AddrSet::default();
        for (lo, hi) in spans(written)? {
            w.insert_range(lo, hi);
        }
        let control: Vec<(u16, Vec<u16>)> = control.into_iter().collect();
        let l = Learn::new(&control, w, explicit);
        Ok(PyLearner(if bits { l.with_bits() } else { l }))
    }

    /// Calls learned from so far.
    #[getter]
    fn calls(&self) -> u32 {
        self.0.calls()
    }

    /// Classes learned from a census, one call of each tainted (reads of memory no call
    /// writes alike).
    #[getter]
    fn classes(&self) -> usize {
        self.0.classes()
    }

    /// ``{"persistent", "deps", "edges", "sites", "stored", "addressed", "gated", "exits",
    /// "written", "registers_read", "registers_written"}`` as little-endian arrays: uint32 locations
    /// read before written by some call and written by some; uint64 ``loc << 32 | src``, the end-of-call ``loc`` depending on
    /// entry ``src`` (``loc`` itself included); uint64 ``pc << 16 | next``; uint64
    /// ``(pc << 2 | kind) << 18 | loc``, ``loc`` tainting a load's (0) or store's (1) address,
    /// where control goes (2) or a data store's byte (3) at ``pc``; explicit only, uint64
    /// ``loc << 32 | src`` over every data store to memory ``loc``, ``src`` tainting its byte,
    /// its address, or the conditions it is stored under; uint16 PCs that ended a call; uint16
    /// addresses some call wrote; uint32 registers ``persistent`` may hold that some call
    /// reads before writing; uint32 registers some call wrote. With ``bits``, ``"bit_sites"``
    /// uint64 ``(pc << 2 | kind) << 26 | loc << 8 | bits``, the bits of ``loc`` tainting a site
    /// of kind 0-2; ``"bit_deps"`` uint64 ``loc << 32 | src`` ascending and ``"bit_rows"`` per key
    /// a uint64 8x8 matrix, row ``i`` the bits of ``src`` bit ``i`` of ``loc`` depends on.
    fn learned<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let l = self.0.learned();
        let d = PyDict::new(py);
        let le32: Vec<u8> = l.persistent.iter().flat_map(|v| v.to_le_bytes()).collect();
        let le64 = |v: &[u64]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
        let le16 = |v: &[u16]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
        d.set_item("persistent", PyBytes::new(py, &le32))?;
        d.set_item("deps", PyBytes::new(py, &le64(&l.deps)))?;
        d.set_item("edges", PyBytes::new(py, &le64(&l.edges)))?;
        d.set_item("sites", PyBytes::new(py, &le64(&l.sites)))?;
        d.set_item("stored", PyBytes::new(py, &le64(&l.stored)))?;
        d.set_item("addressed", PyBytes::new(py, &le64(&l.addressed)))?;
        d.set_item("gated", PyBytes::new(py, &le64(&l.gated)))?;
        d.set_item("exits", PyBytes::new(py, &le16(&l.exits)))?;
        d.set_item("written", PyBytes::new(py, &le16(&l.written)))?;
        let le32 = |v: &[u32]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
        d.set_item("registers_read", PyBytes::new(py, &le32(&l.registers_read)))?;
        let regs = le32(&l.registers_written);
        d.set_item("registers_written", PyBytes::new(py, &regs))?;
        d.set_item("bit_sites", PyBytes::new(py, &le64(&l.bit_sites)))?;
        d.set_item("bit_deps", PyBytes::new(py, &le64(&l.bit_deps)))?;
        d.set_item("bit_rows", PyBytes::new(py, &le64(&l.bit_rows)))?;
        Ok(d)
    }
}

/// The calls of an entry sorted into classes by what a `Learner` sees of each
/// (`jennings_core::Census`), filled by `Core.census`.
///
/// ``Census(cells)``: ``cells`` (locations as `Core.orbit` takes them) recorded at each
/// call's entry.
/// ``Inputs(inputs, volatile, cuts, lead, budget, returns=False)``: the check of the data
/// loads of the addresses ``inputs`` that `Core.check_inputs` runs calls under
/// (`jennings_core::Check`): ``volatile`` the addresses that hold no state, calls after the
/// first ``lead`` cut at ``cuts``, at most ``budget`` runs made again; ``returns`` keeps X, Y
/// and the flags held otherwise at a return apart (`Check::returns`).
#[pyclass(module = "jennings._core", name = "Inputs")]
pub struct PyInputs(Check);

#[pymethods]
impl PyInputs {
    #[new]
    #[pyo3(signature = (inputs, volatile, cuts, lead, budget, returns=false))]
    fn new(
        inputs: Vec<u16>,
        volatile: Vec<u16>,
        cuts: Vec<u16>,
        lead: usize,
        budget: u64,
        returns: bool,
    ) -> Self {
        let (i, v) = (inputs.into_iter().collect(), volatile.into_iter().collect());
        let check = Check::new(i, v, &cuts, lead, budget.min(MAX_FORKS));
        PyInputs(if returns { check.returns() } else { check })
    }

    /// What the calls run so far found: ``calls``, ``reads`` (``(pc, address)``),
    /// ``segments`` (``(pc, address, segment)``), ``depends`` (``(pc, address, call, value,
    /// change, at, to, was, location)``, ``change`` one of "edge", "access", "ends", "read",
    /// "state"), ``reached`` (``(pc, address, volatile)``), ``forks``, ``windows``,
    /// ``alike``, ``exhausted``, ``pending`` (``(pc, address, call, value, registers)``) and
    /// ``live`` (a register mask).
    fn checked<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let got = self.0.checked();
        let depends: Vec<_> = got
            .depends
            .iter()
            .map(|d| {
                let (change, at, to, was, loc) = match d.change {
                    Change::Edge { at, to, was } => ("edge", at, to, was, 0),
                    Change::Access { at } => ("access", at, 0, 0, 0),
                    Change::Ends { at } => ("ends", at, 0, 0, 0),
                    Change::Read { at } => ("read", at, 0, 0, 0),
                    Change::State { loc } => ("state", 0, 0, 0, loc),
                };
                (d.pc, d.addr, d.call, d.value, change, at, to, was, loc)
            })
            .collect();
        let d = PyDict::new(py);
        d.set_item("calls", got.calls)?;
        d.set_item("reads", got.reads)?;
        d.set_item("segments", got.segments)?;
        d.set_item("depends", depends)?;
        d.set_item("reached", got.reached)?;
        d.set_item("forks", got.forks)?;
        d.set_item("windows", got.windows)?;
        d.set_item("alike", got.alike)?;
        d.set_item("exhausted", got.exhausted)?;
        d.set_item("pending", got.pending)?;
        d.set_item("live", got.live)?;
        Ok(d)
    }
}

#[pyclass(module = "jennings._core", name = "Census")]
pub struct PyCensus(Census);

#[pymethods]
impl PyCensus {
    #[new]
    fn new(cells: Vec<u32>) -> PyResult<Self> {
        Ok(PyCensus(Census::new(locations(cells)?)))
    }

    /// Calls run so far.
    #[getter]
    fn calls(&self) -> usize {
        self.0.calls()
    }

    /// Distinct classes of those calls.
    #[getter]
    fn classes(&self) -> usize {
        self.0.classes()
    }

    /// The class of call `call`, None past the calls run.
    fn class_of(&self, call: usize) -> Option<u32> {
        self.0.class(call)
    }

    /// The first call of class `class`, None past the classes seen.
    fn first(&self, class: usize) -> Option<usize> {
        self.0.first(class)
    }

    /// The census of the first `calls` calls (`jennings_core::Census::prefix`): None unless
    /// they end the census or precede a class's first call.
    fn prefix(&self, calls: usize) -> Option<PyCensus> {
        self.0.prefix(calls).map(PyCensus)
    }

    /// One byte per call per cell, cell after cell: the cells at each call's entry.
    fn columns<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.columns.concat())
    }

    /// ``{"edges", "accesses", "exits", "written"}``, each ``(items, calls)`` as little-endian
    /// arrays in order of first sight: uint64 ``pc << 16 | next``, uint64 ``pc << 19 | kind <<
    /// 16 | address`` (an access's kind as `Core.learn` notes it, its address before any
    /// remap), uint16 PCs ending a call and uint16 addresses written, each with the uint32
    /// call it was first seen in.
    fn firsts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let at =
            |v: &mut dyn Iterator<Item = u32>| v.flat_map(u32::to_le_bytes).collect::<Vec<u8>>();
        for (name, e) in [("edges", &self.0.edges), ("accesses", &self.0.accesses)] {
            let keys: Vec<u8> = e.iter().flat_map(|x| x.0.to_le_bytes()).collect();
            let calls = at(&mut e.iter().map(|x| x.1));
            d.set_item(name, (PyBytes::new(py, &keys), PyBytes::new(py, &calls)))?;
        }
        for (name, v) in [("exits", &self.0.exits), ("written", &self.0.written)] {
            let items: Vec<u8> = v.iter().flat_map(|x| x.0.to_le_bytes()).collect();
            let calls = at(&mut v.iter().map(|x| x.1));
            d.set_item(name, (PyBytes::new(py, &items), PyBytes::new(py, &calls)))?;
        }
        Ok(d)
    }
}

/// ``Digraph(n, src, dst)``: the graph of the edges ``src[i] -> dst[i]`` over nodes
/// ``0..n``, condensed to its strongly connected components, numbered sinks first.
#[pyclass(module = "jennings._core", name = "Digraph", frozen)]
pub struct PyDigraph(Graph);

#[pymethods]
impl PyDigraph {
    #[new]
    fn new(py: Python<'_>, n: usize, src: Vec<u32>, dst: Vec<u32>) -> PyResult<Self> {
        if src.len() != dst.len() {
            return Err(PyValueError::new_err("src and dst differ in length"));
        }
        if src.iter().chain(&dst).any(|&v| v as usize >= n) {
            return Err(PyValueError::new_err("a node is out of range"));
        }
        let edges: Vec<(u32, u32)> = src.into_iter().zip(dst).collect();
        Ok(PyDigraph(py.detach(|| Graph::new(n, &edges))))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The component of each node.
    fn components(&self) -> Vec<u32> {
        self.0.components().to_vec()
    }

    /// The nodes of each component, ascending.
    fn members(&self) -> Vec<Vec<u32>> {
        (0..self.0.len())
            .map(|c| self.0.members(c).to_vec())
            .collect()
    }

    /// The components with an edge into component ``c``, ascending.
    fn predecessors(&self, c: usize) -> PyResult<Vec<u32>> {
        match c < self.0.len() {
            true => Ok(self.0.predecessors(c).to_vec()),
            false => Err(PyValueError::new_err("no such component")),
        }
    }

    /// The components no edge leaves, ascending.
    fn sinks(&self) -> Vec<u32> {
        self.0.sinks()
    }

    /// Per list of components in ``seeds``, the nodes of those components and of their
    /// ancestors, ascending.
    fn closed(&self, py: Python<'_>, seeds: Vec<Vec<u32>>) -> PyResult<Vec<Vec<u32>>> {
        if seeds.iter().flatten().any(|&c| c as usize >= self.0.len()) {
            return Err(PyValueError::new_err("no such component"));
        }
        Ok(py.detach(|| seeds.iter().map(|s| self.0.closed(s)).collect()))
    }

    /// The edges on the longest path between components, 0 without components.
    fn longest(&self) -> usize {
        self.0.longest()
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

/// The observers of one pass over calls (`jennings_core::Valued`): the fetches of the cells
/// of the 64 KiB `mask` from the 64 KiB `held`, read by `length` and `addressing` as
/// `Core.fetch_calls` reads them, and with `pairs` the pairs placed as `Core.slot_calls`
/// places them.
#[pyclass(module = "jennings._core", name = "Valued")]
pub struct PyValued(Valued);

#[pymethods]
impl PyValued {
    #[new]
    #[pyo3(signature = (mask, held, length, addressing, code, accesses, indexes, wrap, points_x,
        pairs=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mask: &Bound<'_, PyAny>,
        held: &Bound<'_, PyAny>,
        length: &Bound<'_, PyAny>,
        addressing: &Bound<'_, PyAny>,
        code: &Bound<'_, PyAny>,
        accesses: &Bound<'_, PyAny>,
        indexes: &Bound<'_, PyAny>,
        wrap: Vec<u16>,
        points_x: &Bound<'_, PyAny>,
        pairs: bool,
    ) -> PyResult<Self> {
        let (mask, held, code) = (octets(mask)?, octets(held)?, octets(code)?);
        if mask.len() != 0x10000 || held.len() != 0x10000 || code.len() != 0x10000 {
            return Err(PyValueError::new_err("mask, held and code are 64 KiB"));
        }
        let ops = Opcodes {
            length: table(length)?,
            addressing: table(addressing)?.map(|v| v != 0),
        };
        let t = Slots {
            accesses: table(accesses)?,
            indexes: table(indexes)?.map(|v| v != 0),
            wrap: wrap
                .try_into()
                .map_err(|_| PyValueError::new_err("wrap has one entry per opcode"))?,
            points_x: table(points_x)?.map(|v| v != 0),
        };
        let cells = (0..=0xFFFFu16).filter(|&a| mask[a as usize] != 0).collect();
        Ok(PyValued(Valued::new(held, cells, ops, code, t, pairs)))
    }

    /// Calls seen so far.
    #[getter]
    fn calls(&self) -> usize {
        self.0.calls
    }

    /// Note too, from the next call on, every value the bytes of the 64 KiB `mask` hold,
    /// starting from those of the 64 KiB `start` (as a `Stored` in the same pass).
    fn store(&mut self, mask: &Bound<'_, PyAny>, start: &Bound<'_, PyAny>) -> PyResult<()> {
        self.0.stored = Some(PyStored::new(mask, start)?.0);
        Ok(())
    }

    /// The `Stored.values` of what `store` asked for; None where it was not.
    fn stored<'py>(&self, py: Python<'py>) -> Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        self.0.stored.as_ref().map(|s| stored_values(py, s))
    }

    /// `(cells, values, fetched, other)`: the cells ascending as little-endian uint16, per cell
    /// a 32-byte little-endian bitmap of the values it held when fetched, whether it was
    /// fetched and whether some fetch formed no address or transfer, one byte each.
    #[allow(clippy::type_complexity)]
    fn cells<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let s = &self.0.seen;
        let cells: Vec<u8> = s.cells.iter().flat_map(|a| a.to_le_bytes()).collect();
        let values: Vec<u8> = s
            .values
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let flags = |v: &[bool]| v.iter().map(|&b| b as u8).collect::<Vec<u8>>();
        (
            PyBytes::new(py, &cells),
            PyBytes::new(py, &values),
            PyBytes::new(py, &flags(&s.fetched)),
            PyBytes::new(py, &flags(&s.other)),
        )
    }

    /// `(pairs, open)` as `Core.slot_calls` gives them with `pairs_only`.
    fn pairs<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Vec<u16>) {
        let p = &self.0.placed;
        (
            PyBytes::new(py, &sorted(p.pairs.iter().copied())),
            p.open.iter().copied().collect(),
        )
    }
}

/// The values the bytes of `mask` (0/1 per address) hold over calls (`jennings_core::Stored`):
/// each byte's value in `start` (a byte per address) and every value `Core.stored_calls` writes.
#[pyclass(module = "jennings._core", name = "Stored")]
pub struct PyStored(Stored);

#[pymethods]
impl PyStored {
    #[new]
    fn new(mask: &Bound<'_, PyAny>, start: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (mask, start) = (octets(mask)?, octets(start)?);
        if mask.len() != 0x10000 || start.len() != 0x10000 {
            return Err(PyValueError::new_err("mask and start are 64 KiB"));
        }
        let cells: AddrSet = (0..=0xFFFFu16).filter(|&a| mask[a as usize] != 0).collect();
        Ok(PyStored(Stored::new(&cells, &start)))
    }

    /// Calls seen so far.
    #[getter]
    fn calls(&self) -> usize {
        self.0.calls
    }

    /// `(cells, values)`: the bytes ascending as little-endian uint16, and per byte a
    /// little-endian bitmap, a bit per value, of the values it has held.
    fn values<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        stored_values(py, &self.0)
    }
}

/// `Stored.values` of `s`.
fn stored_values<'py>(py: Python<'py>, s: &Stored) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
    let cells: Vec<u8> = s.cells.iter().flat_map(|a| a.to_le_bytes()).collect();
    let values: Vec<u8> = (s.values.iter())
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    (PyBytes::new(py, &cells), PyBytes::new(py, &values))
}

/// ``periods(rows, subsets)``: per column list of ``subsets``, of the uint8 C- or
/// Fortran-contiguous 2-D buffer ``rows`` on those columns, ``((preperiod, period), t)``: the
/// first row equal there to an earlier one (None if none), and the first ``t`` from the
/// preperiod with rows ``t`` and ``t + period`` equal there and rows ``t + 1`` and
/// ``t + 1 + period`` not (None if none).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn periods_of(
    py: Python<'_>,
    rows: &Bound<'_, PyAny>,
    subsets: Vec<Vec<usize>>,
) -> PyResult<Vec<(Option<(usize, usize)>, Option<usize>)>> {
    let buf = PyBuffer::<u8>::get(rows)?;
    let shape = buf.shape();
    let by_row = shape.len() == 2 && shape[1] > 1 && !buf.is_fortran_contiguous();
    if shape.len() != 2 || !(buf.is_c_contiguous() || buf.is_fortran_contiguous()) {
        return Err(PyValueError::new_err(
            "rows is a contiguous 2-D uint8 array",
        ));
    }
    let (n, width) = (shape[0], shape[1]);
    if subsets.iter().flatten().any(|&c| c >= width) {
        return Err(PyValueError::new_err("a column is out of range"));
    }
    // SAFETY: `buf` keeps the contiguous export alive and unmoved until it is dropped.
    let data = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
    let got = py.detach(|| {
        let mut owned: Vec<Vec<u8>> = vec![Vec::new(); width];
        if by_row {
            let mut used: Vec<usize> = subsets.iter().flatten().copied().collect();
            used.sort_unstable();
            used.dedup();
            used.iter().for_each(|&c| owned[c] = vec![0; n]);
            for (t, row) in data.chunks_exact(width).enumerate() {
                for &c in &used {
                    owned[c][t] = row[c];
                }
            }
        }
        let cols: Vec<&[u8]> = (0..width)
            .map(|c| match by_row {
                true => &owned[c][..],
                false => &data[c * n..(c + 1) * n],
            })
            .collect();
        periods(&cols, &subsets)
    });
    Ok(got.into_iter().map(|p| (p.first, p.conflict)).collect())
}

/// ``follow_units(ram, regs, pc, acc, max_cycles, cells, rows, kept, tail, period, units,
/// volatile, chain, runs, memo=True)``: per ``(own, context)`` column lists of ``units``,
/// ``(repeated, runs, steps, accesses, edges)`` of following it through the kept cycle of
/// ``rows`` (bytes, ``len(cells)`` per call) from ``ram`` and ``regs`` ``(a, x, y, sp, p)``
/// (``docs/memo.md``), its situations run through a memo or, without ``memo``, each alone.
#[pyfunction]
#[pyo3(signature = (ram, regs, pc, acc, max_cycles, cells, rows, kept, tail, period, units, volatile, chain, runs, memo=true))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn follow_units<'py>(
    py: Python<'py>,
    ram: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pc: u16,
    acc: i64,
    max_cycles: u64,
    cells: Vec<u32>,
    rows: &[u8],
    kept: usize,
    tail: usize,
    period: usize,
    units: Vec<(Vec<usize>, Vec<usize>)>,
    volatile: Vec<(u32, u32)>,
    chain: u64,
    runs: u64,
    memo: bool,
) -> PyResult<Vec<(bool, u64, u64, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>> {
    let width = cells.len();
    let ram: &[u8; 0x10000] = ram
        .try_into()
        .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
    let fits = width > 0 && rows.len().is_multiple_of(width) && rows.len() / width > tail + period;
    if !fits || period == 0 || kept > width {
        return Err(PyValueError::new_err("rows do not hold the kept cycle"));
    }
    if units
        .iter()
        .any(|(o, c)| o.iter().chain(c).any(|&i| i >= width))
    {
        return Err(PyValueError::new_err("a column is out of range"));
    }
    let mut cpu = Cpu::new();
    (cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3);
    cpu.set_p(regs.4);
    let mut vol = AddrSet::default();
    for (lo, hi) in volatile {
        vol.insert_range(lo, hi);
    }
    let units: Vec<KeptUnit> = units
        .into_iter()
        .map(|(own, context)| KeptUnit { own, context })
        .collect();
    let got = py.detach(|| {
        let routine = Routine {
            ram,
            cpu: &cpu,
            cells: &cells,
            pc,
            acc: acc as u8,
            max_cycles,
            volatile: &vol,
        };
        let cycle = KeptCycle {
            rows,
            width,
            kept,
            tail,
            period,
        };
        follow_all(&routine, &cycle, &units, (chain, runs), memo)
    });
    let sorted = |s: jennings_core::kept::Events| {
        let mut v: Vec<u64> = s.into_iter().collect();
        v.sort_unstable();
        v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>()
    };
    Ok(got
        .into_iter()
        .map(|f| {
            let (a, e) = (sorted(f.accesses), sorted(f.edges));
            (
                f.repeated,
                f.runs,
                f.steps,
                PyBytes::new(py, &a),
                PyBytes::new(py, &e),
            )
        })
        .collect())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Memory>()?;
    m.add_class::<Core>()?;
    m.add_class::<PyRemap>()?;
    m.add_class::<PyLearner>()?;
    m.add_class::<PyCensus>()?;
    m.add_class::<PyCancel>()?;
    m.add_class::<PyValued>()?;
    m.add_class::<PyStored>()?;
    m.add_class::<PyInputs>()?;
    m.add_class::<PyDigraph>()?;
    m.add_class::<PyMachine>()?;
    m.add_class::<machine::PyMem>()?;
    m.add_function(wrap_pyfunction!(periods_of, m)?)?;
    m.add_function(wrap_pyfunction!(follow_units, m)?)?;
    m.add("REG", REG)?;
    m.add("CONST", CONST)?;
    m.add("BASE", BASE)?;
    m.add("MAX_SEGMENTS", MAX_SEGMENTS)?;
    m.add("MAX_FORKS", MAX_FORKS)?;
    Ok(())
}
