//! Rust acceleration for critical kernels.
//!
//! This crate provides optional implementations of selected kernels from
//! the blowout model in Rust using pyo3 and ndarray.  For now only
//! placeholders are provided; real implementations should be added when
//! profiling indicates that the Python/NumPy versions are a bottleneck.

use pyo3::prelude::*;

/// A placeholder function that could be replaced with an accelerated DP.
#[pyfunction]
fn placeholder() -> PyResult<()> {
    println!("Rust acceleration not yet implemented");
    Ok(())
}

/// Module definition
#[pymodule]
fn ah_accel(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(placeholder, m)?)?;
    Ok(())
}
