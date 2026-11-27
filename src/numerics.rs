mod cpu;
#[cfg(feature = "cuda")]
mod gpu;
mod vector3;

pub(crate) use cpu::{
    component_norm_sqr_cpu, integrate_map, integrate_map2,
    normalize_component_cpu,
};
#[cfg(feature = "cuda")]
pub(crate) use gpu::{
    component_norm_unweighted_gpu, fft_z2z_in_place, fft_z2z_into,
    fft_z2z_slabs_in_place, fft_z2z_slabs_into, normalize_component_gpu,
};
pub(crate) use vector3::normalize_vector3;
