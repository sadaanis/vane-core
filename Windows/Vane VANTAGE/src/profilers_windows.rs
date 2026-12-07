//! Native Windows developer & GPU profiling tool probes (PIX, `RenderDoc`, wgsl-analyzer, Blender).

use std::env;

/// Availability status of native Windows profiling & authoring companions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct WindowsStudioTools {
    /// True if `pixtool.exe` or `WinPixEventRuntime.dll` is present in `PATH`.
    pub pix_available: bool,
    /// True if `renderdoccmd.exe` or `qrenderdoc.exe` is present in `PATH`.
    pub renderdoc_available: bool,
    /// True if `wgsl-analyzer.exe` is present in `PATH`.
    pub wgsl_analyzer_available: bool,
    /// True if `blender.exe` is present in `PATH`.
    pub blender_available: bool,
}

fn find_in_path(bins: &[&str]) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| bins.iter().any(|b| dir.join(b).is_file()))
}

/// Probes native Windows companion tools cleanly without spawning subprocesses.
pub fn probe_windows_studio_tools() -> WindowsStudioTools {
    WindowsStudioTools {
        pix_available: find_in_path(&["pixtool.exe", "WinPixEventRuntime.dll"]),
        renderdoc_available: find_in_path(&["renderdoccmd.exe", "qrenderdoc.exe"]),
        wgsl_analyzer_available: find_in_path(&["wgsl-analyzer.exe"]),
        blender_available: find_in_path(&["blender.exe"]),
    }
}
