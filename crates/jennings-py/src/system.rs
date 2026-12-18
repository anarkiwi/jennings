//! `jennings._core.System`: cores on one timeline (`jennings_core::system`).

use std::sync::Mutex;

use jennings_core::{CpuCore, Machine, System, Wires};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::machine::PyMachineRun;
use crate::Core;

/// The wires, owned by one system and reached only by the thread holding its lock.
struct Owned(Box<Wires>);

// SAFETY: used only under `PySystem::wires`' lock, by the thread that holds it.
unsafe impl Send for Owned {}

/// A core's clock, or the clocks it may run at, starting at the first.
#[derive(FromPyObject)]
enum Clocks {
    One(u64),
    Many(Vec<u64>),
}

impl Clocks {
    fn list(&self) -> Vec<u64> {
        match self {
            Clocks::One(f) => vec![*f],
            Clocks::Many(v) => v.clone(),
        }
    }
}

/// Cores on one timeline, the first leading: ``System([(core, hz, run), ...], quantum)``,
/// ``hz`` a clock or a list of the clocks the core may run at, starting at the first;
/// ``run`` a ``MachineRun`` or None (docs/multicpu.md).
#[pyclass(module = "jennings._core", name = "System", frozen)]
pub struct PySystem {
    wires: Mutex<Owned>,
    cores: Vec<(Py<Core>, u64, Option<Py<PyMachineRun>>)>,
    quantum: u64,
}

/// The machines a run of a system took out of their runs, one per core.
type Held = Vec<Option<Machine>>;

impl PySystem {
    /// Take each core's machine for a run.
    fn take(&self, py: Python<'_>) -> PyResult<Held> {
        let mut out = Vec::new();
        for (_, _, run) in &self.cores {
            match run {
                Some(r) => match r.bind(py).get().take() {
                    Ok((m, _)) => out.push(Some(m)),
                    Err(e) => {
                        self.put(py, out);
                        return Err(e);
                    }
                },
                None => out.push(None),
            }
        }
        Ok(out)
    }

    fn put(&self, py: Python<'_>, held: Held) {
        for ((_, _, run), m) in self.cores.iter().zip(held) {
            if let (Some(r), Some(m)) = (run, m) {
                r.bind(py).get().put(m, true);
            }
        }
    }

    /// Run `f` on the system with the GIL released, every core and memory claimed.
    fn with<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut System) -> R + Send,
    ) -> PyResult<R> {
        let wires = self.wires.lock().unwrap_or_else(|e| e.into_inner());
        let mut claims = Vec::new();
        for (c, _, _) in &self.cores {
            let c = c.get();
            claims.push(c.owner.claim()?);
            let mem = c.mem.get();
            claims.push(mem.owner.claim()?);
            if mem.flat.watched() {
                return Err(PyValueError::new_err(
                    "a system core's memory has nothing watched or observed",
                ));
            }
        }
        let mut held = self.take(py)?;
        let cores = &self.cores;
        let quantum = self.quantum;
        let w = Ptr(&*wires.0);
        let h = Ptr(held.as_mut_ptr());
        let r = py.detach(move || {
            let (w, h) = (w, h);
            let wires = w.0;
            let mut list: Vec<Box<dyn jennings_core::Core + '_>> = Vec::new();
            for (i, (c, hz, _)) in cores.iter().enumerate() {
                let c = c.get();
                // SAFETY: the wires are locked and every core and memory claimed above, for
                // this call only; `held` outlives it and has one entry per core.
                let machine = unsafe { (*h.0.add(i)).as_mut() };
                list.push(Box::new(CpuCore {
                    // SAFETY: as above: the claimed core's registers, idle otherwise.
                    cpu: unsafe { &mut *c.hot.cpu.get() },
                    mem: &c.mem.get().flat,
                    machine,
                    hz: *hz,
                    index: i as u32,
                }));
            }
            let mut sys = System::new(wires, list, quantum).expect("checked at construction");
            f(&mut sys)
        });
        self.put(py, held);
        drop(claims);
        for (_, _, run) in &self.cores {
            if let Some(r) = run {
                r.bind(py).get().devices().get().failed()?;
            }
        }
        Ok(r)
    }
}

struct Ptr<T>(T);
// SAFETY: see `PySystem::with`.
unsafe impl<T> Send for Ptr<T> {}

#[pymethods]
impl PySystem {
    #[new]
    fn new(
        py: Python<'_>,
        cores: Vec<(Py<Core>, Clocks, Option<Py<PyMachineRun>>)>,
        quantum: u64,
    ) -> PyResult<Self> {
        if quantum == 0 || cores.is_empty() {
            return Err(PyValueError::new_err(
                "a system needs cores and a positive quantum",
            ));
        }
        let clocks: Vec<Vec<u64>> = cores.iter().map(|c| c.1.list()).collect();
        let lists: Vec<&[u64]> = clocks.iter().map(|c| c.as_slice()).collect();
        let wires = Wires::with_clocks(&lists).map_err(PyValueError::new_err)?;
        let cores: Vec<_> = cores
            .into_iter()
            .zip(&clocks)
            .map(|((c, _, r), f)| (c, f[0], r))
            .collect();
        for (i, (core, _, run)) in cores.iter().enumerate() {
            let Some(run) = run else { continue };
            let run = run.bind(py).get();
            let (mut m, entered) = run.take()?;
            if !entered {
                m.enter(core.get().regs()?.cycles);
            }
            wires.connect(i as u32, &mut m);
            run.put(m, true);
        }
        Ok(PySystem {
            wires: Mutex::new(Owned(wires)),
            cores,
            quantum,
        })
    }

    /// Run the leader ``cycles`` more cycles and the others to the same tick.
    fn run(&self, py: Python<'_>, cycles: u64) -> PyResult<()> {
        self.with(py, |s| s.run(cycles))
    }

    /// The whole system's state: each core's (registers, lines, memory, devices), then the
    /// wires'.
    fn save<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let s = self.with(py, |s| s.save())?;
        Ok(PyBytes::new(py, &s))
    }

    /// Restore a :meth:`save` of this system.
    fn load(&self, py: Python<'_>, state: Vec<u8>) -> PyResult<()> {
        self.with(py, |s| s.load(&state))?
            .map_err(PyValueError::new_err)
    }

    /// Run core ``core`` at ``hz`` from its cycle ``cycles`` on (default: its next
    /// instruction), replacing any change planned from there.
    #[pyo3(signature = (core, hz, cycles=None))]
    fn set_clock(&self, core: usize, hz: u64, cycles: Option<u64>) -> PyResult<()> {
        let at = match cycles {
            Some(c) => c,
            None => {
                self.cores
                    .get(core)
                    .ok_or_else(|| PyValueError::new_err("no such core"))?
                    .0
                    .get()
                    .regs()?
                    .cycles
            }
        };
        let wires = self.wires.lock().unwrap_or_else(|e| e.into_inner());
        wires
            .0
            .set_clock(core as u32, hz, at)
            .map_err(PyValueError::new_err)
    }

    /// Each core's clock in Hz at its current instruction.
    #[getter]
    fn clocks(&self) -> Vec<u64> {
        let wires = self.wires.lock().unwrap_or_else(|e| e.into_inner());
        (0..wires.0.cores()).map(|i| wires.0.hz(i)).collect()
    }

    /// Ticks per second: the least common multiple of the clocks.
    #[getter]
    fn ticks_per_second(&self) -> u64 {
        self.wires.lock().unwrap_or_else(|e| e.into_inner()).0.lcm
    }

    /// The lines held low as of the leader's next instruction.
    #[getter]
    fn low(&self, py: Python<'_>) -> PyResult<u32> {
        self.with(py, |s| s.wires.low_at(s.now()))
    }
}

impl Drop for PySystem {
    fn drop(&mut self) {
        Python::attach(|py| {
            for (_, _, run) in &self.cores {
                let Some(run) = run else { continue };
                let run = run.bind(py).get();
                if let Ok((mut m, entered)) = run.take() {
                    // SAFETY: a null pointer detaches.
                    unsafe { m.attach(std::ptr::null(), 0) };
                    run.put(m, entered);
                }
            }
        })
    }
}
