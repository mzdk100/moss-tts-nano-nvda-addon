//! Measures the same streaming engine and PCM pipeline used by the NVDA driver.
#[path = "../audio.rs"]
mod audio;
#[path = "../runtime.rs"]
mod runtime;

use audio::{Params, Pipeline, SAMPLE_RATE};
use futures_util::StreamExt;
use moss_tts_nano::MossTtsNano;
use serde_json::json;
use std::{env, error::Error, path::PathBuf, process::ExitCode, time::Instant};

const PROMPTS: [&str; 2] = [
    "Settings.",
    "The voice settings are open. Use the arrow keys to select a synthesizer.",
];

async fn measure(engine: &mut MossTtsNano, text: &str) -> Result<(f64, f64), Box<dyn Error>> {
    let start = Instant::now();
    let mut stream = engine.synth_stream(text);
    let mut pipeline = Pipeline::new(SAMPLE_RATE as usize, Params::default())?;
    let mut first_ms = None;
    let mut bytes = 0;
    while let Some(samples) = stream.next().await {
        let chunk = pipeline.push(&samples?);
        if !chunk.is_empty() {
            first_ms.get_or_insert_with(|| start.elapsed().as_secs_f64() * 1_000.0);
            bytes += chunk.len();
        }
    }
    bytes += pipeline.finish().len();
    let audio_seconds = bytes as f64 / (f64::from(SAMPLE_RATE) * 2.0);
    Ok((
        first_ms.ok_or("The model returned no PCM.")?,
        start.elapsed().as_secs_f64() / audio_seconds,
    ))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    (values[(values.len() - 1) / 2] + values[middle]) / 2.0
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model_dir, codec_dir, library, device] = args.as_slice() else {
        return Err("Usage: moss_tts_nano_calibrate MODEL_DIR CODEC_DIR ORT_DLL DEVICE".into());
    };
    let device = device.to_str().ok_or("Invalid device argument.")?;
    let library = PathBuf::from(library);
    let load_start = Instant::now();
    runtime::configure(&library, device)?;
    let tokio = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()?;
    tokio.block_on(async {
        let mut engine = MossTtsNano::builder()
            .model_dir(PathBuf::from(model_dir))
            .codec_dir(PathBuf::from(codec_dir))
            .cuda_device(runtime::cuda_device(device))
            .voice("Junhao")
            .build()
            .await?;
        let load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;
        let mut first = Vec::new();
        let mut slowest_rtf = 0.0_f64;
        let mut cold_ms = None;
        let mut prompts = Vec::new();
        for prompt in PROMPTS {
            let warmup = measure(&mut engine, prompt).await?;
            cold_ms.get_or_insert(warmup.0);
            let mut first_for_prompt = [0.0; 3];
            let mut rtf_for_prompt = [0.0; 3];
            for index in 0..3 {
                let (latency, ratio) = measure(&mut engine, prompt).await?;
                first_for_prompt[index] = latency;
                rtf_for_prompt[index] = ratio;
            }
            first.extend(first_for_prompt);
            let prompt_rtf = median(&mut rtf_for_prompt);
            slowest_rtf = slowest_rtf.max(prompt_rtf);
            prompts.push(json!({
                "text": prompt,
                "first_ms": median(&mut first_for_prompt),
                "rtf": prompt_rtf,
            }));
        }
        println!(
            "{}",
            json!({
                "device": device,
                "load_ms": load_ms,
                "cold_first_ms": cold_ms,
                "first_ms": median(&mut first),
                "rtf": slowest_rtf,
                "prompts": prompts,
            })
        );
        Ok(())
    })
}

fn main() -> ExitCode {
    if let Err(error) = run() {
        eprintln!("{error}");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
