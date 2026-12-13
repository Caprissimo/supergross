use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::closure::Closure;
use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid1DGpu, Grid2DGpu, Grid3DGpu};
use crate::initialization::azimuthal_mode_weight_ratios;
use crate::kernels::{
    GeneralKernels, compile_gaussian_modes_1d, compile_gaussian_modes_2d,
    compile_gaussian_modes_3d, compile_initialization_1d,
    compile_initialization_2d, compile_initialization_3d,
};
use crate::numerics::normalize_component_gpu;

pub(super) fn initialize_psi_1d<F>(
    psi: &mut CudaSlice<double2>,
    grid: &Grid1DGpu,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    init: &Closure<F>,
    general: &GeneralKernels,
) -> Result<()> {
    let kernel = compile_initialization_1d(&state.context, init)?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state, general)?;
    state.check_normalization_error_gpu()
}

pub(super) fn initialize_psi_2d<F>(
    psi: &mut CudaSlice<double2>,
    grid: &Grid2DGpu,
    size_y_pow: u32,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    init: &Closure<F>,
    general: &GeneralKernels,
) -> Result<()> {
    let kernel = compile_initialization_2d(&state.context, init)?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .arg(&grid.y.pos)
            .arg(&size_y_pow)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state, general)?;
    state.check_normalization_error_gpu()
}

pub(super) fn initialize_psi_3d<F>(
    psi: &mut CudaSlice<double2>,
    grid: &Grid3DGpu,
    size_y_pow: u32,
    size_z_pow: u32,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    init: &Closure<F>,
    general: &GeneralKernels,
) -> Result<()> {
    let kernel = compile_initialization_3d(&state.context, init)?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .arg(&grid.y.pos)
            .arg(&grid.z.pos)
            .arg(&size_y_pow)
            .arg(&size_z_pow)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state, general)?;
    state.check_normalization_error_gpu()
}

pub(super) fn initialize_psi_gaussian_modes_1d(
    psi: &mut CudaSlice<double2>,
    grid: &Grid1DGpu,
    length: f64,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    omega: f64,
    coefficients: &[f64],
    general: &GeneralKernels,
) -> Result<()> {
    let kernel = compile_gaussian_modes_1d(&state.context)?;
    let coefficient_count = coefficients.len() as u64;
    let coefficients = state.stream.clone_htod(coefficients)?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .arg(&omega)
            .arg(&length)
            .arg(&coefficients)
            .arg(&coefficient_count)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state, general)?;
    state.check_normalization_error_gpu()
}

pub(super) fn initialize_psi_gaussian_modes_2d(
    psi: &mut CudaSlice<double2>,
    grid: &Grid2DGpu,
    size_y_pow: u32,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    omega: (f64, f64),
    coefficients: &[f64],
    general: &GeneralKernels,
) -> Result<()> {
    let kernel = compile_gaussian_modes_2d(&state.context)?;
    let coefficient_count = coefficients.len() as u64;
    let weight_ratios = azimuthal_mode_weight_ratios(omega, coefficients.len());
    let weight_ratios = state.stream.clone_htod(&weight_ratios)?;
    let coefficients = state.stream.clone_htod(coefficients)?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .arg(&grid.y.pos)
            .arg(&size_y_pow)
            .arg(&omega.0)
            .arg(&omega.1)
            .arg(&coefficients)
            .arg(&weight_ratios)
            .arg(&coefficient_count)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state, general)?;
    state.check_normalization_error_gpu()
}

pub(super) fn initialize_psi_gaussian_modes_3d(
    psi: &mut CudaSlice<double2>,
    grid: &Grid3DGpu,
    size_y_pow: u32,
    size_z_pow: u32,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    omega: (f64, f64, f64),
    coefficients: &[f64],
    general: &GeneralKernels,
) -> Result<()> {
    let kernel = compile_gaussian_modes_3d(&state.context)?;
    let coefficient_count = coefficients.len() as u64;
    let weight_ratios =
        azimuthal_mode_weight_ratios((omega.0, omega.1), coefficients.len());
    let weight_ratios = state.stream.clone_htod(&weight_ratios)?;
    let coefficients = state.stream.clone_htod(coefficients)?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .arg(&grid.y.pos)
            .arg(&grid.z.pos)
            .arg(&size_y_pow)
            .arg(&size_z_pow)
            .arg(&omega.0)
            .arg(&omega.1)
            .arg(&omega.2)
            .arg(&coefficients)
            .arg(&weight_ratios)
            .arg(&coefficient_count)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state, general)?;
    state.check_normalization_error_gpu()
}
