use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
};
use ort::{
    environment::GlobalThreadPoolOptions,
    ep::{
        ArenaExtendStrategy, CUDA, DirectML, ExecutionProviderDispatch, cuda::ConvAlgorithmSearch,
    },
};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    thread::available_parallelism,
};

struct Runtime {
    path: PathBuf,
    device: String,
    _dependencies: Vec<Library>,
}

static ACTIVE_RUNTIME: Mutex<Option<Runtime>> = Mutex::new(None);

fn provider(device: &str) -> Result<Option<ExecutionProviderDispatch>, String> {
    if device == "cpu" {
        return Ok(None);
    }
    let (backend, index) = device
        .split_once(':')
        .ok_or("Expected cpu, directml:<adapter>, or cuda:<device>.")?;
    let index = index
        .parse::<i32>()
        .ok()
        .filter(|&value| value >= 0)
        .ok_or("Invalid GPU device index.")?;
    let provider = match backend {
        "directml" => DirectML::default().with_device_id(index).build(),
        "cuda" => CUDA::default()
            .with_device_id(index)
            // Variable prompt lengths should not cause the arena to reserve
            // another power of two of VRAM on a laptop GPU.
            .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
            .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
            .with_conv_max_workspace(false)
            .build(),
        _ => return Err(format!("Unknown inference backend {backend}")),
    };
    Ok(Some(provider.error_on_failure()))
}

fn load_library(path: &Path) -> Result<Library, String> {
    // Load absolute paths from the add-on. Resolve dependencies beside the DLL
    // or in the standard Windows search directories.
    unsafe {
        Library::load_with_flags(
            path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    }
    .map_err(|error| format!("Could not load {}: {error}", path.display()))
}

/// Configure the environment inherited by the upstream engine's ONNX sessions.
pub fn configure(path: &Path, device: &str) -> Result<(), String> {
    if !path.is_absolute() {
        return Err("The ONNX Runtime path must be absolute.".into());
    }
    let mut active = ACTIVE_RUNTIME.lock().unwrap();
    if let Some(active) = active.as_ref() {
        if active.path != path || active.device != device {
            return Err("Restart NVDA to change the MOSS-TTS-Nano inference device.".into());
        }
        return Ok(());
    }
    let providers: Vec<_> = provider(device)?.into_iter().collect();
    let directory = path.parent().ok_or("Missing directory for ONNX Runtime.")?;
    let dependencies = [
        "DirectML.dll",
        "cudart64_12.dll",
        "cublasLt64_12.dll",
        "cublas64_12.dll",
        "cufft64_11.dll",
        "cudnn64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_ops64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_heuristic64_9.dll",
        "cudnn_engines_precompiled64_9.dll",
        "cudnn_engines_runtime_compiled64_9.dll",
    ];
    let mut libraries = dependencies
        .iter()
        .map(|name| directory.join(name))
        .filter(|path| path.is_file())
        .map(|path| load_library(&path))
        .collect::<Result<Vec<_>, _>>()?;
    libraries.push(load_library(path)?);

    let runtime = ort::init_from(path).map_err(|error| error.to_string())?;
    let threads = available_parallelism()
        .map_or(4, |count| count.get())
        .clamp(2, 4);
    // Sharing a pool avoids having six independent sessions spin on the same cores.
    let pool = GlobalThreadPoolOptions::default()
        .with_intra_threads(threads)
        .and_then(|pool| pool.with_spin_control(false))
        .map_err(|error| error.to_string())?;
    if !runtime
        .with_name("MOSS-TTS-Nano")
        .with_global_thread_pool(pool)
        .with_execution_providers(providers)
        .commit()
    {
        return Err("The MOSS-TTS-Nano ONNX Runtime environment was already configured.".into());
    }
    *active = Some(Runtime {
        path: path.into(),
        device: device.into(),
        _dependencies: libraries,
    });
    Ok(())
}

pub fn cuda_device(device: &str) -> Option<i32> {
    device.strip_prefix("cuda:").and_then(|id| id.parse().ok())
}
