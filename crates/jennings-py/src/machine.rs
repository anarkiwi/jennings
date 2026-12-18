//! `jennings._core.Machine`: [`Devices`] as a Python class.

use std::ops::Deref;
use std::sync::Mutex;

use jennings_core::Machine;
use jennings_machine::Devices;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub use jennings_machine::{PyMem, PyWires};

/// Devices and the call schedule: ``Machine(devices, period, entry)``, ``devices``
/// ``"jennings.device.v1"`` capsules or Python objects (``jennings.machine``).
#[pyclass(module = "jennings._core", name = "Machine", frozen)]
pub struct PyMachine(Devices);

impl Deref for PyMachine {
    type Target = Devices;

    fn deref(&self) -> &Devices {
        &self.0
    }
}

#[pymethods]
impl PyMachine {
    #[new]
    fn new(devices: Vec<Bound<'_, PyAny>>, period: Vec<u64>, entry: u64) -> PyResult<Self> {
        Devices::new(devices, period, entry).map(PyMachine)
    }

    /// `[(lo, hi)]`: the addresses the devices answer.
    fn answered(&self) -> Vec<(u32, u32)> {
        self.0.answered()
    }

    /// Whether runs without the devices cannot stand for their calls: a device gives the
    /// entry registers or writes memory as calls leave.
    fn hosted(&self) -> bool {
        self.0.hosted()
    }

    /// `[(lo, hi)]`: the devices' input addresses.
    fn inputs(&self) -> Vec<(u32, u32)> {
        self.0.inputs()
    }

    /// `[(lo, hi)]`: the addresses whose writes may change a stealing part's stalls.
    fn controls(&self) -> Vec<(u32, u32)> {
        self.0.controls()
    }

    /// `[(lo, hi)]` of `volatile` less the answered addresses, plus the inputs where `inputs`.
    #[pyo3(signature = (volatile, inputs=true))]
    fn volatile(&self, volatile: Vec<(u32, u32)>, inputs: bool) -> Vec<(u32, u32)> {
        self.0.volatile(volatile, inputs)
    }

    /// A :class:`MachineRun` of fresh instances, which keeps their state across runs.
    fn start(slf: &Bound<'_, Self>) -> PyResult<PyMachineRun> {
        Ok(PyMachineRun {
            m: Mutex::new(Some((slf.get().fresh()?, false))),
            devices: slf.clone().unbind(),
        })
    }

    /// The largest `m` with `m` plus the steal bounds of fresh instances within `max_cycles`.
    fn cap(&self, max_cycles: u64) -> PyResult<u64> {
        self.0.cap(max_cycles)
    }
}

/// Instances of a :class:`Machine`'s devices kept across runs: ``run_until(machine=run)``
/// continues where the last run on it left them, its first run entering them on the CPU's
/// cycle count; :meth:`save` and :meth:`load` checkpoint them.
#[pyclass(module = "jennings._core", name = "MachineRun", frozen)]
pub struct PyMachineRun {
    /// The instances and whether a run entered them; None while a run holds them. Declared
    /// before `devices`, whose templates own the ops the instances drop through.
    m: Mutex<Option<(Machine, bool)>>,
    devices: Py<PyMachine>,
}

impl PyMachineRun {
    /// The instances for a run, and whether they were entered.
    pub fn take(&self) -> PyResult<(Machine, bool)> {
        self.lock()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("the machine run is in use"))
    }

    /// Put back what [`PyMachineRun::take`] gave.
    pub fn put(&self, m: Machine, entered: bool) {
        *self.lock() = Some((m, entered));
    }

    pub fn devices(&self) -> &Py<PyMachine> {
        &self.devices
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<(Machine, bool)>> {
        self.m.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl PyMachineRun {
    /// The instances' state: whether a run entered them, the schedule's position and each
    /// device's ``save``.
    fn save<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut g = self.lock();
        let (m, entered) = g
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the machine run is in use"))?;
        let mut out = vec![*entered as u8];
        out.extend(m.save());
        Ok(PyBytes::new(py, &out))
    }

    /// Restore a :meth:`save` of this run's devices.
    fn load(&self, state: &[u8]) -> PyResult<()> {
        let mut g = self.lock();
        let (m, entered) = g
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("the machine run is in use"))?;
        if state.len() != 1 + m.save().len() {
            return Err(PyValueError::new_err("a machine state of another layout"));
        }
        m.load(&state[1..]);
        *entered = state[0] != 0;
        Ok(())
    }

    /// Whether a run entered the instances.
    #[getter]
    fn entered(&self) -> PyResult<bool> {
        self.lock()
            .as_ref()
            .map(|m| m.1)
            .ok_or_else(|| PyRuntimeError::new_err("the machine run is in use"))
    }
}
