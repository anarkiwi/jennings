//! Devices from capsules or Python objects and the call schedule (docs/devices.md), made into
//! a fresh [`Machine`] for each run: `jennings._core.Machine`'s, and any other extension's
//! that drives jennings machines.

pub mod hooks;

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use jennings_core::device::{
    Device, Layout, Mem, Ops, Part, ABI, ALL_BANKS, NEVER, SCHEDULES, STEALS, WRITES_MEMORY,
};
use jennings_core::system::{self, JnWires, Wire};
use jennings_core::{AddrSet, Machine};
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The capsule name a native device carries.
const CAPSULE: &std::ffi::CStr = c"jennings.device.v1";

/// The first error a Python device raised in a run, shared by its clones.
type Failure = Arc<Mutex<Option<PyErr>>>;

/// A Python device instance as the ABI sees it.
struct PyCtx {
    obj: Py<PyAny>,
    canon: Vec<usize>,
    save: usize,
    err: Failure,
}

impl PyCtx {
    fn call<'py, T: for<'a> FromPyObject<'a, 'py>>(
        &self,
        py: Python<'py>,
        name: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
        or: T,
    ) -> T {
        let got = self
            .obj
            .bind(py)
            .call_method1(name, args)
            .and_then(|r| r.extract::<T>().map_err(Into::into));
        got.unwrap_or_else(|e| {
            self.err.lock().expect("lock").get_or_insert(e);
            or
        })
    }

    fn act<'py>(&self, py: Python<'py>, name: &str, args: impl pyo3::call::PyCallArgs<'py>) {
        if let Err(e) = self.obj.bind(py).call_method1(name, args) {
            self.err.lock().expect("lock").get_or_insert(e);
        }
    }

    fn bytes<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
        out: &mut [u8],
    ) {
        let got: Vec<u8> = self.call(py, name, args, vec![0; out.len()]);
        if got.len() == out.len() {
            out.copy_from_slice(&got);
        } else {
            let e = PyValueError::new_err(format!(
                "{name} gave {} bytes, not {}",
                got.len(),
                out.len()
            ));
            self.err.lock().expect("lock").get_or_insert(e);
        }
    }
}

unsafe fn ctx<'a>(c: *const c_void) -> &'a PyCtx {
    &*(c as *const PyCtx)
}

unsafe extern "C" fn py_clone(c: *const c_void) -> *mut c_void {
    let me = ctx(c);
    Python::attach(|py| {
        let obj: Option<Py<PyAny>> = me.call(py, "clone", (), None);
        let obj = obj.unwrap_or_else(|| me.obj.clone_ref(py));
        let new = PyCtx {
            obj,
            canon: me.canon.clone(),
            save: me.save,
            err: me.err.clone(),
        };
        Box::into_raw(Box::new(new)) as *mut c_void
    })
}
unsafe extern "C" fn py_drop(c: *mut c_void) {
    Python::attach(|_| drop(Box::from_raw(c as *mut PyCtx)));
}
unsafe extern "C" fn py_read(c: *mut c_void, a: u16, t: u64, f: u32) -> u8 {
    Python::attach(|py| ctx(c).call(py, "read", (a, t, f), 0u8))
}
unsafe extern "C" fn py_write(c: *mut c_void, a: u16, v: u8, t: u64, f: u32) {
    Python::attach(|py| ctx(c).act(py, "write", (a, v, t, f)))
}
unsafe extern "C" fn py_ready(c: *mut c_void, t: u64) -> u64 {
    Python::attach(|py| ctx(c).call(py, "ready", (t,), t))
}
unsafe extern "C" fn py_busy(c: *mut c_void, t: u64) -> u64 {
    Python::attach(|py| ctx(c).call(py, "busy", (t,), t))
}
unsafe extern "C" fn py_bound(c: *const c_void, n: u64) -> u64 {
    Python::attach(|py| ctx(c).call(py, "steal_bound", (n,), NEVER))
}
unsafe extern "C" fn py_enter(c: *mut c_void, t: u64) {
    Python::attach(|py| ctx(c).act(py, "enter", (t,)))
}
/// The proof's memory as a Python device's ``leave`` gets it: ``read(addr)`` and
/// ``write(addr, value)``, valid during that call only.
#[pyclass(module = "jennings._core", name = "MemView", unsendable)]
pub struct PyMem(std::cell::Cell<*const Mem>);

impl PyMem {
    fn mem(&self) -> PyResult<&Mem> {
        let p = self.0.get();
        if p.is_null() {
            return Err(PyValueError::new_err("a memory view outlived its leave"));
        }
        // SAFETY: set only for the `leave` call the view is valid for.
        Ok(unsafe { &*p })
    }
}

#[pymethods]
impl PyMem {
    /// The byte at ``addr``.
    fn read(&self, addr: u16) -> PyResult<u8> {
        Ok(self.mem()?.read(addr))
    }

    /// Set the byte at ``addr``.
    fn write(&self, addr: u16, value: u8) -> PyResult<()> {
        self.mem()?.write(addr, value);
        Ok(())
    }
}

/// A Python device's view of the wires of the system it runs in (``attach``):
/// ``drive(line, low, t)``, ``level(line, t)``, ``clock(hz, t)``, ``schedule``, ``edge`` and
/// ``gate`` on its machine cycles.
#[pyclass(module = "jennings._core", name = "Wires", frozen)]
pub struct PyWires {
    w: usize,
    #[pyo3(get)]
    core: u32,
}

impl PyWires {
    fn wire(&self) -> PyResult<Wire> {
        let w = self.w as *const JnWires;
        if !system::live(w) {
            return Err(PyValueError::new_err("wires outlived their system"));
        }
        Ok(Wire { w, core: self.core })
    }
}

#[pymethods]
impl PyWires {
    /// Pull ``line`` low (``low``) or release it on machine cycle ``t``.
    fn drive(&self, line: u32, low: bool, t: u64) -> PyResult<()> {
        self.wire()?.drive(line, low, t);
        Ok(())
    }

    /// Whether ``line`` is high on machine cycle ``t``; with ``jitter``, sampled with the
    /// core's read jitter.
    #[pyo3(signature = (line, t, jitter=false))]
    fn level(&self, line: u32, t: u64, jitter: bool) -> PyResult<bool> {
        let w = self.wire()?;
        Ok(if jitter {
            w.level_jittered(line, t)
        } else {
            w.level(line, t)
        })
    }

    /// Replace the core's changes of the lines in ``mask`` after cycle ``after`` with
    /// ``changes``, ``(cycle, lines held low)``.
    #[pyo3(signature = (after, changes, mask=u32::MAX))]
    fn schedule(&self, after: u64, changes: Vec<(u64, u32)>, mask: u32) -> PyResult<bool> {
        Ok(self.wire()?.schedule(after, &changes, mask))
    }

    /// The first cycle after ``after`` on which the core samples ``line`` at another level,
    /// and whether it is high then; None when none is known yet.
    fn edge(&self, line: u32, after: u64) -> PyResult<Option<(u64, bool)>> {
        Ok(self.wire()?.edge(line, after))
    }

    /// Hold ``out`` low while ``input`` is low and not ``armed``, or high and ``armed``,
    /// from cycle ``t`` on.
    fn gate(&self, out: u32, input: u32, armed: bool, t: u64) -> PyResult<bool> {
        Ok(self.wire()?.gate(out, input, armed, t))
    }

    /// Run the core at ``hz`` from machine cycle ``t`` on; False when ``hz`` is not one of
    /// its clocks or ``t`` is before its current instruction.
    fn clock(&self, hz: u64, t: u64) -> PyResult<bool> {
        Ok(self.wire()?.clock(hz, t))
    }
}

unsafe extern "C" fn py_attach(c: *mut c_void, w: *const JnWires, core: u32) {
    Python::attach(|py| {
        let wires = (!w.is_null())
            .then(|| {
                Py::new(
                    py,
                    PyWires {
                        w: w as usize,
                        core,
                    },
                )
            })
            .transpose();
        match wires {
            Ok(wires) => ctx(c).act(py, "attach", (wires,)),
            Err(e) => {
                ctx(c).err.lock().expect("lock").get_or_insert(e);
            }
        }
    })
}

unsafe extern "C" fn py_leave(c: *mut c_void, t: u64, mem: *const Mem) {
    Python::attach(|py| {
        let Ok(view) = Py::new(py, PyMem(std::cell::Cell::new(mem))) else {
            return;
        };
        ctx(c).act(py, "leave", (t, view.clone_ref(py)));
        view.borrow(py).0.set(std::ptr::null());
    })
}
unsafe extern "C" fn py_next_entry(c: *mut c_void, t: u64) -> u64 {
    Python::attach(|py| ctx(c).call(py, "next_entry", (t,), t))
}
unsafe extern "C" fn py_entry_regs(c: *mut c_void, t: u64, out: *mut u8) {
    let me = ctx(c);
    let out = std::slice::from_raw_parts_mut(out, 4);
    Python::attach(|py| me.bytes(py, "entry_regs", (t,), out))
}
unsafe extern "C" fn py_lines(c: *mut c_void, t: u64) -> u32 {
    Python::attach(|py| ctx(c).call(py, "lines", (t,), 0))
}
unsafe extern "C" fn py_canon(c: *mut c_void, part: u32, t: u64, out: *mut u8) {
    let me = ctx(c);
    let out = std::slice::from_raw_parts_mut(out, me.canon[part as usize]);
    Python::attach(|py| me.bytes(py, "canon", (part, t), out))
}
unsafe extern "C" fn py_save(c: *mut c_void, out: *mut u8) {
    let me = ctx(c);
    let out = std::slice::from_raw_parts_mut(out, me.save);
    Python::attach(|py| me.bytes(py, "save", (), out))
}
unsafe extern "C" fn py_load(c: *mut c_void, state: *const u8) {
    let me = ctx(c);
    let state = std::slice::from_raw_parts(state, me.save);
    Python::attach(|py| me.act(py, "load", (PyBytes::new(py, state),)))
}

static PY_OPS: Ops = Ops {
    clone: py_clone,
    drop: py_drop,
    read: py_read,
    write: py_write,
    ready: py_ready,
    busy: py_busy,
    steal_bound: py_bound,
    enter: py_enter,
    canon: py_canon,
    save: py_save,
    load: py_load,
    leave: py_leave,
    next_entry: None,
    entry_regs: None,
    lines: None,
    attach: None,
};

/// A Python device's template [`Device`] and what it points to.
struct PyDevice {
    device: Device,
    _ops: Box<Ops>,
    _parts: Vec<Part>,
    _spans: Vec<Vec<u32>>,
}

impl Drop for PyDevice {
    fn drop(&mut self) {
        // SAFETY: the template context made in `py_device`, released once.
        unsafe { py_drop(self.device.ctx) }
    }
}

fn spans_of(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u32>> {
    let pairs: Vec<(u32, u32)> = match obj.getattr(name) {
        Ok(v) => v.extract()?,
        Err(_) => Vec::new(),
    };
    Ok(pairs.into_iter().flat_map(|(l, h)| [l, h]).collect())
}

fn py_device(obj: &Bound<'_, PyAny>, err: &Failure) -> PyResult<Box<PyDevice>> {
    let mut spans = Vec::new();
    let mut parts = Vec::new();
    for p in obj.getattr("parts")?.try_iter()? {
        let p = p?;
        let banks: u32 = match p.getattr("banks") {
            Ok(b) => b.extract()?,
            Err(_) => ALL_BANKS,
        };
        spans.push(spans_of(&p, "ranges")?);
        spans.push(spans_of(&p, "inputs")?);
        spans.push(spans_of(&p, "controls")?);
        let steals: bool = p.getattr("steals")?.extract()?;
        let schedules: bool = match p.getattr("schedules") {
            Ok(s) => s.extract()?,
            Err(_) => false,
        };
        parts.push((
            p.getattr("canon_len")?.extract::<u32>()?,
            p.getattr("deps")?.extract::<u32>()?,
            (if steals { STEALS } else { 0 }) | (if schedules { SCHEDULES } else { 0 }),
            banks,
        ));
    }
    let raw: Vec<Part> = parts
        .iter()
        .enumerate()
        .map(|(i, &(canon_len, deps, flags, banks))| Part {
            ranges: spans[3 * i].as_ptr(),
            nranges: spans[3 * i].len() as u32 / 2,
            inputs: spans[3 * i + 1].as_ptr(),
            ninputs: spans[3 * i + 1].len() as u32 / 2,
            controls: spans[3 * i + 2].as_ptr(),
            ncontrols: spans[3 * i + 2].len() as u32 / 2,
            canon_len,
            deps,
            flags,
            banks,
        })
        .collect();
    let save = obj.call_method0("save")?.extract::<Vec<u8>>()?.len();
    let ops = Box::new(Ops {
        next_entry: if obj.hasattr("next_entry")? {
            Some(py_next_entry)
        } else {
            None
        },
        entry_regs: if obj.hasattr("entry_regs")? {
            Some(py_entry_regs)
        } else {
            None
        },
        lines: if obj.hasattr("lines")? {
            Some(py_lines)
        } else {
            None
        },
        attach: if obj.hasattr("attach")? {
            Some(py_attach)
        } else {
            None
        },
        ..PY_OPS
    });
    let ctx = PyCtx {
        obj: obj.clone().unbind(),
        canon: parts.iter().map(|p| p.0 as usize).collect(),
        save,
        err: err.clone(),
    };
    Ok(Box::new(PyDevice {
        device: Device {
            abi: ABI,
            size: std::mem::size_of::<Device>() as u32,
            ops: &*ops,
            ctx: Box::into_raw(Box::new(ctx)) as *mut c_void,
            parts: raw.as_ptr(),
            nparts: raw.len() as u32,
            save_len: save as u32,
            flags: (match obj.getattr("writes_memory") {
                Ok(w) if w.extract::<bool>()? => WRITES_MEMORY,
                _ => 0,
            }) | match obj.getattr("drives") {
                Ok(d) => (d.extract::<u32>()? & 7) << 1,
                _ => 0,
            },
        },
        _ops: ops,
        _parts: raw,
        _spans: spans,
    }))
}

/// Devices and the call schedule: ``devices`` ``"jennings.device.v1"`` capsules or Python
/// objects (``jennings.machine``), ``period`` and ``entry``.
pub struct Devices {
    devices: Vec<*const Device>,
    _capsules: Vec<Py<PyAny>>,
    /// Boxed: `devices` points into each.
    #[allow(clippy::vec_box)]
    _owned: Vec<Box<PyDevice>>,
    layout: Layout,
    period: Vec<u64>,
    entry: u64,
    err: Failure,
}

// SAFETY: the templates are only cloned and laid out, which the ABI allows from any thread.
unsafe impl Send for Devices {}
unsafe impl Sync for Devices {}

impl Devices {
    /// A fresh [`Machine`] for a run.
    pub fn fresh(&self) -> PyResult<Machine> {
        // SAFETY: the templates live as long as `self`.
        unsafe { Machine::new(&self.devices, &self.period, self.entry) }
            .map_err(PyValueError::new_err)
    }

    /// The first error a Python device raised, taken.
    pub fn failed(&self) -> PyResult<()> {
        match self.err.lock().expect("lock").take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// `volatile` less the answered addresses, plus the inputs where `inputs`.
    pub fn volatile_set(&self, volatile: &[(u32, u32)], inputs: bool) -> AddrSet {
        let mut out = AddrSet::default();
        for &(lo, hi) in volatile {
            for a in lo..hi.min(0x10000) {
                if !self.layout.answers(a as u16) {
                    out.insert(a as u16);
                }
            }
        }
        for a in 0..=0xFFFFu16 {
            if inputs && self.layout.input(a) {
                out.insert(a);
            }
        }
        out
    }

    /// `[(lo, hi)]` runs of the addresses passing `test`.
    pub fn runs(&self, test: impl Fn(u16) -> bool) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::new();
        for a in 0..0x10000u32 {
            if !test(a as u16) {
                continue;
            }
            match out.last_mut() {
                Some(r) if r.1 == a => r.1 = a + 1,
                _ => out.push((a, a + 1)),
            }
        }
        out
    }
}

impl Devices {
    /// The devices of `devices` (capsules or Python objects) with the call schedule.
    pub fn new(devices: Vec<Bound<'_, PyAny>>, period: Vec<u64>, entry: u64) -> PyResult<Self> {
        let err: Failure = Arc::default();
        let (mut ptrs, mut caps, mut owned) = (Vec::new(), Vec::new(), Vec::new());
        for d in devices {
            // SAFETY: a capsule's pointer is read only under its own name.
            let p = unsafe {
                if ffi::PyCapsule_CheckExact(d.as_ptr()) != 0 {
                    ffi::PyCapsule_GetPointer(d.as_ptr(), CAPSULE.as_ptr())
                } else {
                    std::ptr::null_mut()
                }
            };
            if !p.is_null() {
                ptrs.push(p as *const Device);
                caps.push(d.unbind());
            } else if unsafe { ffi::PyCapsule_CheckExact(d.as_ptr()) } != 0 {
                return Err(PyErr::take(d.py()).unwrap_or_else(|| PyValueError::new_err("capsule")));
            } else {
                let dev = py_device(&d, &err)?;
                ptrs.push(&dev.device as *const Device);
                owned.push(dev);
            }
        }
        // SAFETY: the templates are kept alive by the machine.
        let layout = unsafe { Layout::of(&ptrs) }.map_err(PyValueError::new_err)?;
        let m = Devices {
            devices: ptrs,
            _capsules: caps,
            _owned: owned,
            layout,
            period,
            entry,
            err,
        };
        m.fresh()?;
        Ok(m)
    }

    /// `[(lo, hi)]`: the addresses the devices answer.
    pub fn answered(&self) -> Vec<(u32, u32)> {
        self.runs(|a| self.layout.answers(a))
    }

    /// Whether runs without the devices cannot stand for their calls: a device gives the
    /// entry registers or writes memory as calls leave.
    pub fn hosted(&self) -> bool {
        self.layout.hosted()
    }

    /// `[(lo, hi)]`: the devices' input addresses.
    pub fn inputs(&self) -> Vec<(u32, u32)> {
        self.runs(|a| self.layout.input(a))
    }

    /// `[(lo, hi)]`: the addresses whose writes may change a stealing part's stalls.
    pub fn controls(&self) -> Vec<(u32, u32)> {
        self.runs(|a| self.layout.control(a))
    }

    /// `[(lo, hi)]` of `volatile` less the answered addresses, plus the inputs where `inputs`.
    pub fn volatile(&self, volatile: Vec<(u32, u32)>, inputs: bool) -> Vec<(u32, u32)> {
        let set = self.volatile_set(&volatile, inputs);
        self.runs(|a| set.contains(a))
    }

    /// The largest `m` with `m` plus the steal bounds of fresh instances within `max_cycles`.
    pub fn cap(&self, max_cycles: u64) -> PyResult<u64> {
        let c = self.fresh()?.cap(max_cycles);
        self.failed()?;
        Ok(c)
    }
}
