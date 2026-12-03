//! Native CPython extension bridging the `moss-tts-nano` streaming TTS engine
//! into NVDA. Exposes [`TtsEngine`], whose [`TtsEngine::speak`] returns an
//! [`AudioStream`] iterator that yields 16-bit mono PCM chunks as the engine
//! decodes each frame — preserving the engine's true streaming end to end.

mod audio;
mod devices;
mod engine;
mod reference;
mod runtime;
mod stream;

use pyo3::prelude::*;

#[pyfunction]
fn inference_devices(py: Python<'_>, nvidia: bool) -> Vec<(String, String)> {
    py.detach(|| devices::available(nvidia))
}

#[pymodule]
fn moss_tts_nano_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<engine::TtsEngine>()?;
    m.add_class::<stream::AudioStream>()?;
    m.add_function(wrap_pyfunction!(inference_devices, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
