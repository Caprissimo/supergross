mod cpu;
#[cfg(feature = "cuda")]
mod gpu;
mod vector3;

pub(crate) use cpu::{
    MIN_PAR_LEN, component_norm_sqr_cpu, fft_2d_inplace_cpu, fft_2d_into_cpu,
    fft_3d_inplace_cpu, fft_3d_into_cpu, fft_inplace_cpu, fft_into_cpu,
    ifft_2d_inplace_cpu, ifft_3d_inplace_cpu, ifft_inplace_cpu, integrate_map,
    integrate_map2, normalize_component_cpu,
};
#[cfg(feature = "cuda")]
pub(crate) use gpu::{
    TRANSPOSE_TILE_SIZE, component_norm_sqr_unweighted_gpu,
    fft_3dy_transpose_into_gpu, fft_inplace_gpu, fft_into_gpu,
    ifft_3dy_transpose_into_gpu, ifft_inplace_gpu, normalize_component_gpu,
};
pub(crate) use vector3::normalize_vector3;
