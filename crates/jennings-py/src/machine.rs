//! `jennings._core.Machine`: [`Devices`] as a Python class.

use std::ops::Deref;

use jennings_machine::Devices;
use pyo3::prelude::*;

pub use jennings_machine::PyMem;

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

    /// The largest `m` with `m` plus the steal bounds of fresh instances within `max_cycles`.
    fn cap(&self, max_cycles: u64) -> PyResult<u64> {
        self.0.cap(max_cycles)
    }
}
