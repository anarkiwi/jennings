//! A memory's Python callbacks as [`Hooks`]: `jennings._core.NativeMemory`'s, and any other
//! extension's that drives a copy of a jennings memory (`NativeMemory.hooks`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use jennings_core::flat::{Access, FlatMemory, Hooks};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

/// The callbacks of a memory's watched and observed addresses.
#[derive(Default)]
pub struct Subs {
    /// `cb(addr)` per read-watched address; a non-None result substitutes the value.
    pub read: HashMap<u16, Vec<Py<PyAny>>>,
    /// `cb(addr, value)` per write-watched address; a non-None result is stored instead.
    pub write: HashMap<u16, Vec<Py<PyAny>>>,
    /// `cb(addr)` after a data load of a load-observed address.
    pub on_load: Option<Py<PyAny>>,
    /// `cb(addr, value)` on a data store of a store-observed address.
    pub on_store: Option<Py<PyAny>>,
}

impl Subs {
    /// The callbacks of `addr`'s reads (`read`) or writes, owned so none is borrowed while
    /// one runs.
    pub fn callbacks(&self, py: Python<'_>, addr: u16, read: bool) -> Vec<Py<PyAny>> {
        let map = if read { &self.read } else { &self.write };
        map.get(&addr)
            .map(|v| v.iter().map(|c| c.clone_ref(py)).collect())
            .unwrap_or_default()
    }

    /// `(watches, read, write, on_load, on_store)`: `flat`'s
    /// [`FlatMemory::save_watches`] and these callbacks, `read` and `write` dicts of lists.
    pub fn to_py<'py>(&self, py: Python<'py>, flat: &FlatMemory) -> PyResult<Bound<'py, PyTuple>> {
        let dict = |m: &HashMap<u16, Vec<Py<PyAny>>>| -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            for (a, cbs) in m {
                let cbs: Vec<Py<PyAny>> = cbs.iter().map(|c| c.clone_ref(py)).collect();
                d.set_item(a, cbs)?;
            }
            Ok(d)
        };
        let watches = PyBytes::new(py, &flat.save_watches());
        let (read, write) = (dict(&self.read)?, dict(&self.write)?);
        let on_load = self.on_load.as_ref().map(|c| c.clone_ref(py));
        let on_store = self.on_store.as_ref().map(|c| c.clone_ref(py));
        (watches, read, write, on_load, on_store).into_pyobject(py)
    }

    /// The callbacks of a [`Subs::to_py`], its watches loaded into `flat`.
    pub fn from_py(obj: &Bound<'_, PyAny>, flat: &FlatMemory) -> PyResult<Subs> {
        type Map = HashMap<u16, Vec<Py<PyAny>>>;
        type Parts = (Vec<u8>, Map, Map, Option<Py<PyAny>>, Option<Py<PyAny>>);
        let (watches, read, write, on_load, on_store): Parts = obj.extract()?;
        flat.load_watches(&watches).map_err(PyValueError::new_err)?;
        Ok(Subs {
            read,
            write,
            on_load,
            on_store,
        })
    }
}

/// Where [`PyHooks`] finds the callbacks, read only with the GIL held.
pub trait Subscribers: Sync {
    fn subs(&self, py: Python<'_>) -> &Subs;

    /// The access a callback is about to be called for: of `addr`, a write where `write`.
    fn note(&self, _addr: u16, _write: bool) {}
}

impl Subscribers for Subs {
    fn subs(&self, _py: Python<'_>) -> &Subs {
        self
    }
}

/// [`Hooks`] calling the Python callbacks; the first exception stops the run (sets `stop`)
/// and is kept, and no callback runs after it.
pub struct PyHooks<'a> {
    m: &'a dyn Subscribers,
    stop: Option<&'a AtomicBool>,
    err: Option<PyErr>,
}

impl<'a> PyHooks<'a> {
    pub fn new(m: &'a dyn Subscribers, stop: Option<&'a AtomicBool>) -> Self {
        PyHooks { m, stop, err: None }
    }

    /// The first exception a callback raised, taken.
    pub fn take_err(&mut self) -> Option<PyErr> {
        self.err.take()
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

    fn observer(&self, py: Python<'_>, load: bool) -> Option<Py<PyAny>> {
        let s = self.m.subs(py);
        let cb = if load { &s.on_load } else { &s.on_store };
        cb.as_ref().map(|c| c.clone_ref(py))
    }
}

impl Hooks for PyHooks<'_> {
    fn read_hit(&mut self, _mem: &FlatMemory, addr: u16, _access: Access) -> Option<u8> {
        if self.err.is_some() {
            return None;
        }
        self.m.note(addr, false);
        Python::attach(|py| {
            let mut out = None;
            for cb in self.m.subs(py).callbacks(py, addr, true) {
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
        self.m.note(addr, true);
        Python::attach(|py| {
            let mut v = v;
            for cb in self.m.subs(py).callbacks(py, addr, false) {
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
            self.m.note(addr, false);
            Python::attach(|py| {
                if let Some(cb) = self.observer(py, true) {
                    if let Err(e) = cb.call1(py, (addr,)) {
                        self.fail(e);
                    }
                }
            })
        }
    }

    fn observe_store(&mut self, _mem: &FlatMemory, addr: u16, v: u8) {
        if self.err.is_none() {
            self.m.note(addr, true);
            Python::attach(|py| {
                if let Some(cb) = self.observer(py, false) {
                    if let Err(e) = cb.call1(py, (addr, v)) {
                        self.fail(e);
                    }
                }
            })
        }
    }
}
