// Modified for the NVDA add-on to reuse ONNX values and keep the attention cache on CUDA.

use {
    super::{
        TtsError,
        config::{PromptTemplates, TtsModelConfig},
    },
    ndarray::{Array1, Array2, Array3, Array4},
    ort::{
        inputs,
        memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
        session::{RunOptions, Session, SessionOutputs, builder::SessionBuilder},
        value::{DynValue, Tensor, TensorRef, Value},
    },
    std::path::Path,
};

pub(super) fn get_session_builder() -> Result<SessionBuilder, TtsError> {
    let builder = Session::builder()?;
    #[cfg(feature = "cuda")]
    let builder = builder.with_execution_providers(&[
        ort::execution_providers::CUDAExecutionProvider::default().build(),
    ])?;

    Ok(builder)
}

/// KV cache: one (key, value) pair per transformer layer.
pub(super) type KvCache = Vec<(Array4<f32>, Array4<f32>)>;
pub(super) type GlobalCache = Vec<DynValue>;

/// Groups all ONNX inference sessions.
pub(super) struct Sessions {
    pub prefill: Session,
    pub decode_step: Session,
    pub local_fixed_sampled_frame: Session,
    pub local_cached_step: Option<Session>,
    pub codec_encode: Session,
    pub codec_decode_step: Session,
}

impl Sessions {
    pub(super) fn load<P>(model_dir: P, codec_dir: P, full_sampling: bool) -> Result<Self, TtsError>
    where
        P: AsRef<Path>,
    {
        let prefill = get_session_builder()?
            .commit_from_file(model_dir.as_ref().join("moss_tts_prefill.onnx"))?;
        let decode_step = get_session_builder()?
            .commit_from_file(model_dir.as_ref().join("moss_tts_decode_step.onnx"))?;
        let local_fixed_sampled_frame = get_session_builder()?.commit_from_file(
            model_dir
                .as_ref()
                .join("moss_tts_local_fixed_sampled_frame.onnx"),
        )?;
        let local_cached_step = if full_sampling {
            Some(
                get_session_builder()?
                    .commit_from_file(model_dir.as_ref().join("moss_tts_local_cached_step.onnx"))?,
            )
        } else {
            None
        };

        let codec_encode = get_session_builder()?
            .commit_from_file(codec_dir.as_ref().join("moss_audio_tokenizer_encode.onnx"))?;

        let codec_decode_step = get_session_builder()?.commit_from_file(
            codec_dir
                .as_ref()
                .join("moss_audio_tokenizer_decode_step.onnx"),
        )?;

        Ok(Self {
            prefill,
            decode_step,
            local_fixed_sampled_frame,
            local_cached_step,
            codec_encode,
            codec_decode_step,
        })
    }
}

/// Build input tensor for prefill.
/// Constructs the multi-row input: special tokens + reference audio codes + text tokens + assistant prompt.
pub(super) fn build_input(
    token_ids: &[i32],
    ref_codes: Option<&Array3<i32>>,
    config: &TtsModelConfig,
    prompt_templates: &PromptTemplates,
) -> Array3<i32> {
    let n = config.n_vq;
    let pad = config.audio_pad_token_id as i32;

    let mut rows = Vec::new();

    // User prompt prefix tokens
    for &t in &prompt_templates.user_prompt_prefix_token_ids {
        rows.push(row_i32(t, pad, n));
    }
    // Audio start token
    rows.push(row_i32(config.audio_start_token_id as i32, pad, n));

    // Reference audio codes: shape [batch=1, frames, channels]
    if let Some(codes) = ref_codes {
        let num_frames = codes.shape()[1];
        for f in 0..num_frames {
            let mut r = vec![config.audio_user_slot_token_id as i32];
            for ch in 0..n {
                r.push(codes[[0, f, ch]]);
            }
            rows.push(r);
        }
    }

    // Audio end token
    rows.push(row_i32(config.audio_end_token_id as i32, pad, n));

    // User prompt after reference tokens
    for &t in &prompt_templates.user_prompt_after_reference_token_ids {
        rows.push(row_i32(t, pad, n));
    }

    // Text tokens
    for &t in token_ids {
        rows.push(row_i32(t, pad, n));
    }

    // Assistant prompt prefix (matching Python: no im_end/im_start between text and assistant)
    for &t in &prompt_templates.assistant_prompt_prefix_token_ids {
        rows.push(row_i32(t, pad, n));
    }
    rows.push(row_i32(config.audio_start_token_id as i32, pad, n));

    // Build 3D array
    let sl = rows.len();
    let w = n + 1;
    let mut arr = Array3::<i32>::zeros((1, sl, w));
    for (i, r) in rows.iter().enumerate() {
        for (j, &v) in r.iter().enumerate() {
            arr[[0, i, j]] = v;
        }
    }

    arr
}

/// Create a single row with token + padding.
fn row_i32(t: i32, pad: i32, n: usize) -> Vec<i32> {
    let mut r = vec![t];
    r.extend(vec![pad; n]);
    r
}

/// Run prefill and leave the attention cache on the execution device.
pub(super) fn run_prefill(
    session: &mut Session,
    ids: Array3<i32>,
    global_layers: usize,
    cuda_device: Option<i32>,
) -> Result<(Array2<f32>, GlobalCache), TtsError> {
    let (b, s) = (ids.shape()[0], ids.shape()[1]);
    let mask = Tensor::from_array(Array2::<i32>::ones((b, s)))?.into_dyn();
    let ids = Tensor::from_array(ids)?.into_dyn();
    run_global(session, &[&ids, &mask], global_layers, cuda_device)
}

/// Advance the global decoder and carry its returned cache into the next step.
pub(super) fn run_decode_step(
    session: &mut Session,
    ids: Array3<i32>,
    past_valid_length: i32,
    kv: &GlobalCache,
    cuda_device: Option<i32>,
) -> Result<(Array2<f32>, GlobalCache), TtsError> {
    let pvl = Tensor::from_array(Array1::from_vec(vec![past_valid_length]))?.into_dyn();
    let ids = Tensor::from_array(ids)?.into_dyn();
    let mut inputs = Vec::with_capacity(2 + kv.len());
    inputs.extend([&ids, &pvl]);
    inputs.extend(kv.iter());
    run_global(session, &inputs, kv.len() / 2, cuda_device)
}

fn run_global(
    session: &mut Session,
    inputs: &[&DynValue],
    layers: usize,
    cuda_device: Option<i32>,
) -> Result<(Array2<f32>, GlobalCache), TtsError> {
    if let Some(device) = cuda_device {
        if inputs.len() != session.inputs().len() {
            return Err(TtsError::Config(
                "Unexpected number of global decoder inputs".into(),
            ));
        }
        let memory = MemoryInfo::new(
            AllocationDevice::CUDA,
            device,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        let mut binding = session.create_binding()?;
        for (input, value) in session.inputs().iter().zip(inputs) {
            binding.bind_input(input.name(), value)?;
        }
        let cpu = MemoryInfo::default();
        for output in session.outputs() {
            let device = if output.name().starts_with("present_") {
                &memory
            } else {
                &cpu
            };
            binding.bind_output_to_device(output.name(), device)?;
        }
        collect_global_outputs(session.run_binding(&binding)?, layers)
    } else {
        let inputs: Vec<_> = inputs.iter().map(|&value| value.into()).collect();
        collect_global_outputs(session.run(inputs.as_slice())?, layers)
    }
}

fn collect_global_outputs(
    mut out: SessionOutputs<'_>,
    layers: usize,
) -> Result<(Array2<f32>, GlobalCache), TtsError> {
    let value = out
        .get("global_hidden")
        .ok_or_else(|| TtsError::Config("Missing global_hidden output".into()))?;
    let (shape, hidden) = value.try_extract_tensor::<f32>()?;
    if shape.len() < 3 || hidden.is_empty() {
        return Err(TtsError::Config("Unexpected global_hidden shape".into()));
    }
    let width = shape[2..].iter().product::<i64>() as usize;
    if width == 0 || width > hidden.len() {
        return Err(TtsError::Config("Invalid global_hidden row length".into()));
    }
    let hidden = Array2::from_shape_vec((1, width), hidden[hidden.len() - width..].to_vec())?;
    let mut cache = Vec::with_capacity(layers * 2);
    for i in 0..layers {
        for name in [format!("present_key_{i}"), format!("present_value_{i}")] {
            cache.push(
                out.remove(&name)
                    .ok_or_else(|| TtsError::Config(format!("Missing output {name}")))?,
            );
        }
    }
    Ok((hidden, cache))
}

/// Run local_fixed_sampled_frame model.
pub async fn run_local_fixed_sampled_frame(
    session: &mut Session,
    global_hidden: &Array2<f32>,
    repetition_seen_mask: &Array3<i32>,
    assistant_random_u: f32,
    audio_random_u: &[f32],
) -> Result<(bool, Vec<i32>), TtsError> {
    let run_options = RunOptions::new()?;
    let n_vq = audio_random_u.len();
    let asst_rand = Array1::<f32>::from_vec(vec![assistant_random_u]);
    let audio_rand = Array2::<f32>::from_shape_fn((1, n_vq), |(_, j)| audio_random_u[j]);
    let out = session
        .run_async(
            inputs![
                TensorRef::from_array_view(global_hidden)?,
                TensorRef::from_array_view(repetition_seen_mask)?,
                TensorRef::from_array_view(&asst_rand)?,
                TensorRef::from_array_view(&audio_rand)?
            ],
            &run_options,
        )?
        .await?;

    let sc = extract_tensor_i32_2d(&out["should_continue"]);
    let ft = extract_tensor_i32_2d(&out["frame_token_ids"]);
    let should_continue = sc[[0, 0]] != 0;
    let frame: Vec<i32> = ft.iter().copied().collect();

    Ok((should_continue, frame))
}

/// Run local_cached_step model (for full sample mode with caching).
#[allow(clippy::too_many_arguments, clippy::vec_init_then_push)]
pub async fn run_local_cached_step(
    session: &mut Session,
    global_hidden: &Array2<f32>,
    text_token_id: i32,
    audio_token_id: i32,
    channel_index: i32,
    step_type: i32,
    past_valid_lengths: i32,
    local_past: &KvCache,
) -> Result<(Vec<f32>, Array2<f32>, KvCache), TtsError> {
    let run_options = RunOptions::new()?;
    let text_tok = Array1::<i32>::from_vec(vec![text_token_id]);
    let audio_tok = Array1::<i32>::from_vec(vec![audio_token_id]);
    let ch_idx = Array1::<i32>::from_vec(vec![channel_index]);
    let stype = Array1::<i32>::from_vec(vec![step_type]);
    let pvl = Array1::<i32>::from_vec(vec![past_valid_lengths]);
    let mut inputs: Vec<ort::session::SessionInputValue> = Vec::new();
    inputs.push(TensorRef::from_array_view(global_hidden)?.into());
    inputs.push(TensorRef::from_array_view(&text_tok)?.into());
    inputs.push(TensorRef::from_array_view(&audio_tok)?.into());
    inputs.push(TensorRef::from_array_view(&ch_idx)?.into());
    inputs.push(TensorRef::from_array_view(&stype)?.into());
    inputs.push(TensorRef::from_array_view(&pvl)?.into());
    for (k, v) in local_past {
        inputs.push(TensorRef::from_array_view(k)?.into());
        inputs.push(TensorRef::from_array_view(v)?.into());
    }

    let out = session.run_async(inputs.as_slice(), &run_options)?.await?;
    let text_logits = extract_tensor_f32_1d(&out["text_logits"]);
    let audio_logits = extract_tensor_f32_2d(&out["audio_logits"]);
    let mut new_past = Vec::new();
    for i in 0..local_past.len() {
        let k = extract_tensor_f32_4d(&out[format!("local_present_key_{}", i).as_str()]);
        let v = extract_tensor_f32_4d(&out[format!("local_present_value_{}", i).as_str()]);
        new_past.push((k, v));
    }

    Ok((text_logits, audio_logits, new_past))
}

/// Encode reference audio to codes.
pub async fn encode_ref(
    session: &mut Session,
    waveform: &Array2<f32>,
) -> Result<Array3<i32>, TtsError> {
    let run_options = RunOptions::new()?;
    let (ch, len) = (waveform.shape()[0], waveform.shape()[1]);
    let arr = Array3::from_shape_vec((1, ch, len), waveform.iter().cloned().collect())?;
    let out = session
        .run_async(
            inputs![
                Tensor::from_array(arr)?,
                Tensor::from_array(Array1::from_vec(vec![len as i32]))?
            ],
            &run_options,
        )?
        .await?;

    // Get actual code length (maybe shorter than the allocated tensor)
    let code_length = {
        let (_, data) = out["audio_code_lengths"].try_extract_tensor::<i32>()?;
        data[0] as usize
    };

    let codes = &out["audio_codes"];
    let (shape, data) = codes.try_extract_tensor::<i32>()?;
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let n_vq = dims[2];
    // Trim to actual code length
    let actual_len = code_length.min(dims[1]);
    let mut trimmed = Array3::<i32>::zeros((1, actual_len, n_vq));
    for f in 0..actual_len {
        for ch in 0..n_vq {
            trimmed[[0, f, ch]] = data[f * n_vq + ch];
        }
    }

    Ok(trimmed)
}

/// Create empty local cached past tensors.
pub(super) fn create_empty_local_cached_past(
    local_layers: usize,
    local_heads: usize,
    local_head_dim: usize,
) -> KvCache {
    (0..local_layers)
        .map(|_| {
            (
                Array4::<f32>::zeros((1, 0, local_heads, local_head_dim)),
                Array4::<f32>::zeros((1, 0, local_heads, local_head_dim)),
            )
        })
        .collect()
}

// Helper functions to extract tensors from ORT outputs

pub(super) fn extract_tensor_f32_1d(v: &Value) -> Vec<f32> {
    let (shape, data) = v.try_extract_tensor::<f32>().unwrap();
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let total: usize = dims.iter().product();
    data[..total].to_vec()
}

pub(super) fn extract_tensor_f32_2d(v: &Value) -> Array2<f32> {
    let (shape, data) = v.try_extract_tensor::<f32>().unwrap();
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    Array2::from_shape_vec((dims[0], dims[1]), data.to_vec()).unwrap()
}

pub(super) fn extract_tensor_i32_2d(v: &Value) -> Array2<i32> {
    let (shape, data) = v.try_extract_tensor::<i32>().unwrap();
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    Array2::from_shape_vec((dims[0], dims[1]), data.to_vec()).unwrap()
}

pub(super) fn extract_tensor_f32_4d(v: &Value) -> Array4<f32> {
    let (shape, data) = v.try_extract_tensor::<f32>().unwrap();
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    assert_eq!(
        dims.len(),
        4,
        "Expected 4D tensor, got {}D: {:?}",
        dims.len(),
        dims
    );
    Array4::from_shape_vec((dims[0], dims[1], dims[2], dims[3]), data.to_vec()).unwrap()
}
