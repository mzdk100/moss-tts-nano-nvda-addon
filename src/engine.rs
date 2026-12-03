//! `TtsEngine` — the Python-facing handle. Owns a dedicated worker thread that
//! holds the `MossTtsNano` engine and a current-thread tokio runtime, and drives
//! `synth_stream` for true streaming synthesis.

use {
    crate::{
        audio::{Params, Pipeline, SAMPLE_RATE},
        reference, runtime,
        stream::{AudioStream, ChunkMsg},
    },
    crossbeam_channel::{SendTimeoutError, Sender, bounded, unbounded},
    futures_util::StreamExt,
    moss_tts_nano::{MossTtsNano, TtsError},
    pyo3::{
        exceptions::{PyRuntimeError, PyValueError},
        prelude::*,
    },
    std::{
        path::{Path, PathBuf},
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, Ordering},
        },
        thread::{self, JoinHandle},
        time::Duration,
    },
};

/// How many decoded chunks may sit in the channel before the worker blocks.
/// Small enough to keep the worker close to real time (true streaming), large
/// enough to absorb playback jitter.
const CHUNK_QUEUE: usize = 32;

/// Which voice the engine should be (re)built with.
enum VoiceSpec {
    Preset(String),
    Clone(PathBuf),
}

/// Commands sent from `TtsEngine` (Python thread) to the worker thread.
enum Command {
    Speak {
        text: String,
        params: Params,
        cancel: Arc<AtomicBool>,
        tx: Sender<ChunkMsg>,
    },
    SetVoice {
        spec: VoiceSpec,
        reply: Sender<Result<(), String>>,
    },
    Shutdown,
}

#[pyclass]
pub struct TtsEngine {
    cmd_tx: Sender<Command>,
    params: Arc<Mutex<Params>>,
    /// Cancel flag of the in-flight utterance, so `stop()` can interrupt it.
    current_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    worker: Option<JoinHandle<()>>,
    #[pyo3(get)]
    sample_rate: u32,
    #[pyo3(get)]
    channels: u32,
    #[pyo3(get)]
    bits_per_sample: u32,
    #[pyo3(get)]
    device: String,
}

#[pymethods]
impl TtsEngine {
    /// Build the engine. Blocks (GIL released) until the ONNX models are loaded.
    #[new]
    #[pyo3(signature = (model_dir, codec_dir, voice = None, *, runtime_path, device = "cpu"))]
    fn new(
        py: Python<'_>,
        model_dir: String,
        codec_dir: String,
        voice: Option<String>,
        runtime_path: &str,
        device: &str,
    ) -> PyResult<Self> {
        let voice = voice.unwrap_or_else(|| "Junhao".to_string());
        py.detach(|| runtime::configure(Path::new(runtime_path), device))
            .map_err(PyRuntimeError::new_err)?;
        let (cmd_tx, cmd_rx) = unbounded::<Command>();
        let (ready_tx, ready_rx) = bounded::<Result<(), String>>(1);

        let model_dir = PathBuf::from(model_dir);
        let codec_dir = PathBuf::from(codec_dir);
        let cuda_device = runtime::cuda_device(device);
        let worker = thread::Builder::new()
            .name("moss-tts-worker".into())
            .spawn(move || {
                worker_main(
                    model_dir,
                    codec_dir,
                    VoiceSpec::Preset(voice),
                    cuda_device,
                    cmd_rx,
                    ready_tx,
                )
            })
            .map_err(|e| PyRuntimeError::new_err(format!("failed to spawn worker: {e}")))?;

        match py.detach(|| ready_rx.recv()) {
            Ok(Ok(())) => Ok(Self {
                cmd_tx,
                params: Arc::new(Mutex::new(Params::default())),
                current_cancel: Arc::new(Mutex::new(None)),
                worker: Some(worker),
                sample_rate: SAMPLE_RATE,
                channels: 1,
                bits_per_sample: 16,
                device: device.into(),
            }),
            Ok(Err(e)) => Err(PyRuntimeError::new_err(e)),
            Err(_) => Err(PyRuntimeError::new_err("worker exited during init")),
        }
    }

    /// Begin synthesizing `text`; returns an iterator of PCM byte chunks.
    fn speak(&self, text: String) -> PyResult<AudioStream> {
        let params = *self.params.lock().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        *self.current_cancel.lock().unwrap() = Some(cancel.clone());

        let (tx, rx) = bounded::<ChunkMsg>(CHUNK_QUEUE);
        self.cmd_tx
            .send(Command::Speak {
                text,
                params,
                cancel: cancel.clone(),
                tx,
            })
            .map_err(|_| PyRuntimeError::new_err("worker not running"))?;

        Ok(AudioStream::new(rx, cancel))
    }

    /// Interrupt the current utterance (barge-in). Safe to call any time.
    fn stop(&self) {
        if let Some(cancel) = self.current_cancel.lock().unwrap().as_ref() {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Switch voice. Pass `wav_path` to clone from a reference WAV, otherwise
    /// `name` selects a built-in preset. Reuses the loaded ONNX sessions.
    #[pyo3(signature = (name = None, wav_path = None))]
    fn set_voice(
        &self,
        py: Python<'_>,
        name: Option<String>,
        wav_path: Option<String>,
    ) -> PyResult<()> {
        let spec = match (wav_path, name) {
            (Some(p), _) => VoiceSpec::Clone(PathBuf::from(p)),
            (None, Some(n)) => VoiceSpec::Preset(n),
            (None, None) => {
                return Err(PyValueError::new_err(
                    "set_voice requires `name` or `wav_path`",
                ));
            }
        };

        let (reply_tx, reply_rx) = bounded::<Result<(), String>>(1);
        self.cmd_tx
            .send(Command::SetVoice {
                spec,
                reply: reply_tx,
            })
            .map_err(|_| PyRuntimeError::new_err("worker not running"))?;

        match py.detach(|| reply_rx.recv()) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(PyRuntimeError::new_err(e)),
            Err(_) => Err(PyRuntimeError::new_err("worker exited during set_voice")),
        }
    }

    /// NVDA rate 0..100 -> pitch-preserving speed factor 0.5x..3.0x.
    fn set_rate(&self, value: i64) {
        self.params.lock().unwrap().speed = map_log(value, 0.5, 3.0);
    }

    /// NVDA pitch 0..100 -> pitch factor 0.5x..2.0x (50 -> 1.0x).
    fn set_pitch(&self, value: i64) {
        self.params.lock().unwrap().pitch = map_log(value, 0.5, 2.0);
    }

    /// NVDA volume 0..100 -> linear gain 0.0..1.0.
    fn set_volume(&self, value: i64) {
        self.params.lock().unwrap().volume = (value.clamp(0, 100) as f32) / 100.0;
    }

    /// Release the worker thread and its models.
    fn terminate(&mut self, py: Python<'_>) {
        self.stop();
        let _ = self.cmd_tx.send(Command::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = py.detach(|| handle.join());
        }
    }
}

impl Drop for TtsEngine {
    fn drop(&mut self) {
        self.stop();
        let _ = self.cmd_tx.send(Command::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn send_audio(tx: &Sender<ChunkMsg>, cancel: &AtomicBool, mut msg: ChunkMsg) -> bool {
    // A paused or abandoned consumer must not leave the worker stuck on a full queue.
    while !cancel.load(Ordering::Relaxed) {
        match tx.send_timeout(msg, Duration::from_millis(20)) {
            Ok(()) => return true,
            Err(SendTimeoutError::Disconnected(_)) => return false,
            Err(SendTimeoutError::Timeout(pending)) => msg = pending,
        }
    }
    false
}

/// Map NVDA's 0..100 onto `[lo, hi]` on a log scale, so the midpoint is the
/// neutral factor 1.0, including when the endpoints are asymmetric.
fn map_log(value: i64, lo: f32, hi: f32) -> f32 {
    let offset = (value.clamp(0, 100) as f32 - 50.0) / 50.0;
    if offset < 0.0 {
        lo.powf(-offset)
    } else {
        hi.powf(offset)
    }
}

// ---------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------

fn worker_main(
    model_dir: PathBuf,
    codec_dir: PathBuf,
    init_voice: VoiceSpec,
    cuda_device: Option<i32>,
    cmd_rx: crossbeam_channel::Receiver<Command>,
    ready_tx: Sender<Result<(), String>>,
) {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            let _ = ready_tx.send(Err(format!("failed to build tokio runtime: {e}")));
            return;
        }
    };

    let mut engine: Option<MossTtsNano> = match rt.block_on(build_engine(
        &model_dir,
        &codec_dir,
        &init_voice,
        cuda_device,
    )) {
        Ok(engine) => Some(engine),
        Err(e) => {
            let _ = ready_tx.send(Err(e.to_string()));
            return;
        }
    };
    let _ = ready_tx.send(Ok(()));

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            Command::Speak {
                text,
                params,
                cancel,
                tx,
            } => run_speak(&rt, &mut engine, text, params, cancel, tx),
            Command::SetVoice { spec, reply } => {
                // Switch voice on the live engine — only the reference codes are
                // recomputed; the ONNX sessions stay loaded (no multi-second reload).
                let result = match engine.as_mut() {
                    Some(engine) => rt.block_on(apply_voice(engine, &spec)),
                    None => Err("engine not loaded".to_string()),
                };
                let _ = reply.send(result);
            }
            Command::Shutdown => break,
        }
    }
}

async fn build_engine(
    model_dir: &Path,
    codec_dir: &Path,
    voice: &VoiceSpec,
    cuda_device: Option<i32>,
) -> Result<MossTtsNano, TtsError> {
    let mut builder = MossTtsNano::builder()
        .model_dir(model_dir)
        .codec_dir(codec_dir)
        .cuda_device(cuda_device);
    builder = match voice {
        VoiceSpec::Preset(name) => builder.voice(name),
        VoiceSpec::Clone(path) => builder.prompt_audio_path(path),
    };
    builder.build().await
}

/// Change the voice of an already-loaded engine in place. Recomputes only the
/// reference codes (preset lookup, or one codec-encode pass for a clone) and
/// keeps every ONNX session loaded — no multi-second rebuild.
async fn apply_voice(engine: &mut MossTtsNano, spec: &VoiceSpec) -> Result<(), String> {
    match spec {
        VoiceSpec::Preset(name) => engine.set_voice(name).await.map_err(|e| e.to_string()),
        VoiceSpec::Clone(path) => {
            let prompt = reference::prepare(path)?;
            engine
                .set_prompt_audio(prompt.path())
                .await
                .map_err(|e| e.to_string())
        }
    }
}

/// Drive `synth_stream` to completion, pushing processed PCM chunks to `tx`.
/// Dropping `tx` at the end signals end-of-stream to the iterator.
fn run_speak(
    rt: &tokio::runtime::Runtime,
    engine: &mut Option<MossTtsNano>,
    text: String,
    params: Params,
    cancel: Arc<AtomicBool>,
    tx: Sender<ChunkMsg>,
) {
    rt.block_on(async move {
        let engine = match engine.as_mut() {
            Some(engine) => engine,
            None => {
                let _ = tx.send(Err("engine not loaded".to_string()));
                return;
            }
        };

        let mut pipeline = match Pipeline::new(SAMPLE_RATE as usize, params) {
            Ok(pipeline) => pipeline,
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
        };

        let mut stream = engine.synth_stream(&text);
        while !cancel.load(Ordering::Relaxed) {
            let Some(item) = stream.next().await else {
                break;
            };
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            match item {
                Ok(samples) => {
                    let bytes = pipeline.push(&samples);
                    if !bytes.is_empty() && !send_audio(&tx, &cancel, Ok(bytes)) {
                        return; // consumer gone
                    }
                }
                Err(e) => {
                    send_audio(&tx, &cancel, Err(e.to_string()));
                    return;
                }
            }
        }

        if !cancel.load(Ordering::Relaxed) {
            let tail = pipeline.finish();
            if !tail.is_empty() {
                send_audio(&tx, &cancel, Ok(tail));
            }
        }
        // `tx` dropped here -> AudioStream sees the channel close -> StopIteration.
    });
}
