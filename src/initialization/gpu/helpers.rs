use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

use crate::closure::Closure;
use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid1DGpu, Grid2DGpu, Grid3DGpu};
use crate::numerics::normalize_component_gpu;

fn compile_initialization<F>(
    context: &Arc<CudaContext>,
    template: &str,
    init: &Closure<F>,
) -> Result<CudaFunction> {
    let arguments = init
        .arguments()
        .iter()
        .map(|name| format!("double {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    let source = template.replace(
        "__INITIALIZATION__",
        &format!(
            "__device__ auto init({arguments}) {{ {} }}",
            init.cuda_body(),
        ),
    );
    let ptx = compile_ptx(source)?;
    let module = context.load_module(ptx)?;

    Ok(module.load_function("initialize_psi")?)
}

pub(super) fn initialize_psi_1d<F>(
    psi: &mut CudaSlice<double2>,
    grid: &Grid1DGpu,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    init: &Closure<F>,
) -> Result<()> {
    let kernel = compile_initialization(
        &state.context,
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/initialization/one_dimension.cu"
        )),
        init,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(&kernel)
            .arg(&mut *psi)
            .arg(&grid.x.pos)
            .launch(state.launch_config)?;
    }

    normalize_component_gpu(psi, target_unweighted_norm, state)?;
    state.check_normalization_error_gpu()
}

pub(super) fn initialize_psi_2d<F>(
    psi: &mut CudaSlice<double2>,
    grid: &Grid2DGpu,
    size_y_pow: u32,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    init: &Closure<F>,
) -> Result<()> {
    let kernel = compile_initialization(
        &state.context,
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/initialization/two_dimensions.cu"
        )),
        init,
    )?;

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

    normalize_component_gpu(psi, target_unweighted_norm, state)?;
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
) -> Result<()> {
    let kernel = compile_initialization(
        &state.context,
        include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/initialization/three_dimensions.cu"
        )),
        init,
    )?;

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

    normalize_component_gpu(psi, target_unweighted_norm, state)?;
    state.check_normalization_error_gpu()
}
