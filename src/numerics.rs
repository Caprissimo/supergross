mod cpu;
#[cfg(feature = "cuda")]
mod gpu;

pub(crate) use cpu::{
    component_norm_sqr, integrate_map, integrate_map2, normalize_component,
};
#[cfg(feature = "cuda")]
pub(crate) use gpu::{
    ResidualWorkspaceGpu, component_norm_unweighted_gpu, compute_residual_gpu,
    fft_z2z_in_place, fft_z2z_into, normalize_component_with,
};
