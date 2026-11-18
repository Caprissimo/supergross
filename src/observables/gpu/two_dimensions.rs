use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid2D, Grid2DGpu};
use crate::kernels::GeneralKernels;
use crate::numerics::fft_z2z_into;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MomentumQuantities {
    pub(super) norm_sqr: f64,
    pub(super) px: f64,
    pub(super) py: f64,
    pub(super) px_sqr: f64,
    pub(super) py_sqr: f64,
}

pub(super) fn momentum_quantities(
    psi: &CudaSlice<double2>,
    fft_workspace: &mut CudaSlice<double2>,
    grid: &Grid2D,
    grid_gpu: &Grid2DGpu,
    state: &mut StateGpu,
    general: &GeneralKernels,
    momentum_quantities: &CudaFunction,
) -> Result<MomentumQuantities> {
    let reduce_sums = &general.reduce_sums;
    let grid_size = grid.grid_size as u32;
    let stream = &state.stream;
    let workspace = &mut state.reduction_workspace;
    let config = workspace.launch_config;
    fft_z2z_into(
        psi,
        fft_workspace,
        stream,
        &grid_gpu.fft,
        FftDirection::Forward,
    )?;
    let weight = grid.dxdy * grid.grid_size_inv;
    unsafe {
        let mut partials = workspace.partials_mut(5);
        stream
            .launch_builder(momentum_quantities)
            .arg(&*fft_workspace)
            .arg(&grid_gpu.x.mom)
            .arg(&grid_gpu.y.mom)
            .arg(&mut partials)
            .arg(&grid_size)
            .arg(&grid.y.size_pow)
            .launch(config)?;
    }

    let quantities = workspace.reduce::<5>(reduce_sums, weight, stream)?;
    let [norm_sqr, px, py, px_sqr, py_sqr] = quantities;
    Ok(MomentumQuantities {
        norm_sqr,
        px,
        py,
        px_sqr,
        py_sqr,
    })
}

pub(super) fn angular_momentum(
    psi: &CudaSlice<double2>,
    fft_workspace: &mut CudaSlice<double2>,
    grid: &Grid2D,
    grid_gpu: &Grid2DGpu,
    state: &mut StateGpu,
    general: &GeneralKernels,
    kernel: &CudaFunction,
    norm_sqr: f64,
) -> Result<f64> {
    let reduce_sums = &general.reduce_sums;
    let grid_size = grid.grid_size as u32;
    let stream = &state.stream;
    let workspace = &mut state.reduction_workspace;
    let config = workspace.launch_config;

    let mut angular_momentum = 0.0;
    for (fft, r, p, momentum_x, weight) in [
        (
            &grid_gpu.fft_y,
            &grid_gpu.x.pos,
            &grid_gpu.y.mom,
            false,
            grid.dxdy * grid.y.size_inv,
        ),
        (
            &grid_gpu.fft_x,
            &grid_gpu.y.pos,
            &grid_gpu.x.mom,
            true,
            -grid.dxdy * grid.x.size_inv,
        ),
    ] {
        fft_z2z_into(psi, fft_workspace, stream, fft, FftDirection::Forward)?;

        unsafe {
            let mut partials = workspace.partials_mut(1);
            stream
                .launch_builder(kernel)
                .arg(&*fft_workspace)
                .arg(r)
                .arg(p)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&grid.y.size_pow)
                .arg(&momentum_x)
                .launch(config)?;
        }

        let [contribution] =
            workspace.reduce::<1>(reduce_sums, weight, stream)?;
        angular_momentum += contribution;
    }

    Ok(angular_momentum / norm_sqr)
}
