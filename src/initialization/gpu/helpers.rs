use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::closure::Closure;
use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid1DGpu, Grid2DGpu, Grid3DGpu};
use crate::kernels::{
    GeneralKernels, compile_initialization_1d, compile_initialization_2d,
    compile_initialization_3d,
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
