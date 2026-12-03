//! Prepare a short, audible prompt without changing the saved recording.

use {
    crate::audio::SAMPLE_RATE,
    rodio::{Decoder, Source, source::UniformSourceIterator},
    std::{
        fs::File,
        io::{self, BufWriter, Write},
        num::{NonZeroU16, NonZeroU32},
        path::Path,
    },
    tempfile::NamedTempFile,
};

const REFERENCE_SECONDS: usize = 6;
const SCAN_SECONDS: usize = 45;
const BLOCK_FRAMES: usize = (SAMPLE_RATE / 10) as usize;

pub fn prepare(path: &Path) -> Result<NamedTempFile, String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    let decoder = Decoder::try_from(file).map_err(|error| error.to_string())?;
    let channels = decoder.channels().min(NonZeroU16::new(2).unwrap());
    let source =
        UniformSourceIterator::new(decoder, channels, NonZeroU32::new(SAMPLE_RATE).unwrap());
    let channels = usize::from(channels.get());
    let samples: Vec<f32> = source
        .take(SCAN_SECONDS * SAMPLE_RATE as usize * channels)
        .collect();
    let clip = select_clip(&samples, channels)?;
    let mut temporary = tempfile::Builder::new()
        .prefix("moss-reference-")
        .suffix(".wav")
        .tempfile()
        .map_err(|error| error.to_string())?;
    write_wave(temporary.as_file_mut(), clip, channels as u16)
        .map_err(|error| error.to_string())?;
    Ok(temporary)
}

fn select_clip(samples: &[f32], channels: usize) -> Result<&[f32], String> {
    let frame_aligned = samples.len() / channels * channels;
    let samples = &samples[..frame_aligned];
    let block_size = BLOCK_FRAMES * channels;
    let activity: Vec<f32> = samples
        .chunks(block_size)
        .map(|block| block.iter().map(|sample| sample.abs()).sum::<f32>() / block.len() as f32)
        .collect();
    let peak = activity.iter().copied().fold(0.0, f32::max);
    if peak < 0.001 {
        return Err("The reference recording contains no audible signal.".into());
    }

    let window = (REFERENCE_SECONDS * 10).min(activity.len());
    let threshold = (0.08 * peak).max(0.001);
    let mut best = 0;
    let mut best_score = 0;
    for (index, blocks) in activity.windows(window).enumerate() {
        let score = blocks.iter().filter(|&&level| level >= threshold).count();
        if score > best_score {
            best = index;
            best_score = score;
        }
    }
    let start = best * block_size;
    let end = (start + window * block_size).min(samples.len());
    Ok(&samples[start..end])
}

fn write_wave(file: &mut File, samples: &[f32], channels: u16) -> io::Result<()> {
    let mut writer = BufWriter::new(file);
    let bytes = (samples.len() * 2) as u32;
    writer.write_all(b"RIFF")?;
    writer.write_all(&(36 + bytes).to_le_bytes())?;
    writer.write_all(b"WAVEfmt ")?;
    writer.write_all(&16_u32.to_le_bytes())?;
    writer.write_all(&1_u16.to_le_bytes())?;
    writer.write_all(&channels.to_le_bytes())?;
    writer.write_all(&SAMPLE_RATE.to_le_bytes())?;
    writer.write_all(&(SAMPLE_RATE * u32::from(channels) * 2).to_le_bytes())?;
    writer.write_all(&(channels * 2).to_le_bytes())?;
    writer.write_all(&16_u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&bytes.to_le_bytes())?;
    for sample in samples {
        let pcm = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        writer.write_all(&pcm.to_le_bytes())?;
    }
    writer.flush()
}
