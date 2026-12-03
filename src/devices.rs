use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library};
use std::ffi::CStr;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};

pub fn available(nvidia: bool) -> Vec<(String, String)> {
    let mut devices = Vec::new();
    // DXGI adapter indices are the ones used by the DirectML provider.
    if let Ok(factory) = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() } {
        for index in 0.. {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { adapter.GetDesc1() } {
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                let name = String::from_utf16_lossy(&desc.Description);
                devices.push((
                    format!("directml:{index}"),
                    name.trim_end_matches('\0').into(),
                ));
            }
        }
    }
    if nvidia {
        devices.extend(cuda_devices().unwrap_or_default());
    }
    devices.push(("cpu".into(), "CPU".into()));
    devices
}

fn cuda_devices() -> Option<Vec<(String, String)>> {
    // Use the display driver's CUDA ordinals. They can differ from DXGI
    // adapter indices on machines with both integrated and discrete graphics.
    unsafe {
        let driver = Library::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
        let init = driver
            .get::<unsafe extern "system" fn(u32) -> i32>(b"cuInit")
            .ok()?;
        let count = driver
            .get::<unsafe extern "system" fn(*mut i32) -> i32>(b"cuDeviceGetCount")
            .ok()?;
        let get = driver
            .get::<unsafe extern "system" fn(*mut i32, i32) -> i32>(b"cuDeviceGet")
            .ok()?;
        let name = driver
            .get::<unsafe extern "system" fn(*mut std::ffi::c_char, i32, i32) -> i32>(
                b"cuDeviceGetName",
            )
            .ok()?;
        let mut length = 0;
        if init(0) != 0 || count(&mut length) != 0 {
            return None;
        }
        let mut devices = Vec::new();
        for index in 0..length {
            let mut device = 0;
            let mut buffer = [0_u8; 256];
            if get(&mut device, index) == 0
                && name(buffer.as_mut_ptr().cast(), buffer.len() as i32, device) == 0
                && let Ok(name) = CStr::from_bytes_until_nul(&buffer)
            {
                devices.push((format!("cuda:{index}"), name.to_string_lossy().into_owned()));
            }
        }
        Some(devices)
    }
}
