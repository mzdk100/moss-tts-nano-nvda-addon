//! `AudioStream` — a Python iterator yielding PCM byte chunks as the engine
//! produces them. Blocking `recv()` happens with the GIL released so other
//! Python threads (e.g. NVDA's main thread) keep running during inference.

use {
    crossbeam_channel::Receiver,
    pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyBytes},
    std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Message carried from the worker to the iterator: either a PCM chunk or a
/// terminal error string. End-of-stream is signalled by the channel closing.
pub type ChunkMsg = Result<Vec<u8>, String>;

/// Iterator over one utterance's audio. Iterating drives true streaming:
/// each `__next__` returns the next decoded chunk the moment it is ready.
#[pyclass]
pub struct AudioStream {
    rx: Receiver<ChunkMsg>,
    cancel: Arc<AtomicBool>,
    finished: bool,
}

impl AudioStream {
    pub fn new(rx: Receiver<ChunkMsg>, cancel: Arc<AtomicBool>) -> Self {
        Self {
            rx,
            cancel,
            finished: false,
        }
    }
}

#[pymethods]
impl AudioStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyBytes>>> {
        if self.finished || self.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        // Release the GIL while waiting for the next chunk from the worker.
        let msg = py.detach(|| self.rx.recv());
        if self.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        match msg {
            Ok(Ok(bytes)) => Ok(Some(PyBytes::new(py, &bytes).unbind())),
            Ok(Err(e)) => {
                self.finished = true;
                Err(PyRuntimeError::new_err(e))
            }
            // Sender dropped -> utterance complete.
            Err(_) => {
                self.finished = true;
                Ok(None)
            }
        }
    }

    /// Stop producing audio for this utterance (used by the driver on barge-in).
    fn close(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for AudioStream {
    fn drop(&mut self) {
        // If the consumer abandons the iterator, tell the worker to stop.
        self.cancel.store(true, Ordering::Relaxed);
    }
}
