//! Native Linux developer & GPU profiling tool probes (Tracy, `RenderDoc`, wgsl-analyzer, Blender).

use std::env;

/// Availability status of native Linux profiling & authoring companions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct LinuxStudioTools {
    /// True if `tracy-profiler` or `tracy` is present in `PATH`.
    pub tracy_available: bool,
    /// True if `renderdoccmd` or `qrenderdoc` is present in `PATH`.
    pub renderdoc_available: bool,
    /// True if `wgsl-analyzer` is present in `PATH`.
    pub wgsl_analyzer_available: bool,
    /// True if `blender` (used for `bevy_skein` round-trip) is present in `PATH`.
    pub blender_available: bool,
}

fn find_in_path(bins: &[&str]) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| bins.iter().any(|b| dir.join(b).is_file()))
}

/// Probes native Linux companion tools without spawning background UI processes.
pub fn probe_linux_studio_tools() -> LinuxStudioTools {
    LinuxStudioTools {
        tracy_available: find_in_path(&["tracy-profiler", "tracy"]),
        renderdoc_available: find_in_path(&["renderdoccmd", "qrenderdoc"]),
        wgsl_analyzer_available: find_in_path(&["wgsl-analyzer"]),
        blender_available: find_in_path(&["blender"]),
    }
}
