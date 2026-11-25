use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::kernels::GeneralKernels;
use crate::numerics::{fft_z2z_into, fft_z2z_slabs_into};

pub(super) fn angular_momentum_axes(
    psi: &CudaSlice<double2>,
    fft_workspace: &mut CudaSlice<double2>,
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
    state: &mut StateGpu,
    general: &GeneralKernels,
    angular_momentum_axes: &CudaFunction,
    norm_sqr: f64,
) -> Result<(f64, f64, f64)> {
    let grid_size = grid.grid_size as u32;
    let stream = &state.stream;
    let workspace = &mut state.reduction_workspace;
    let config = workspace.launch_config;
    let slab_size = grid.y.size * grid.z.size;

    for (axis, fft, momentum, positive_position, negative_position, weight) in [
        (
            0u32,
            &grid_gpu.fft_x,
            &grid_gpu.x.mom,
            &grid_gpu.z.pos,
            &grid_gpu.y.pos,
            grid.x.size_inv,
        ),
        (
            1,
            &grid_gpu.fft_y,
            &grid_gpu.y.mom,
            &grid_gpu.x.pos,
            &grid_gpu.z.pos,
            grid.y.size_inv,
        ),
        (
            2,
            &grid_gpu.fft_z,
            &grid_gpu.z.mom,
            &grid_gpu.y.pos,
            &grid_gpu.x.pos,
            grid.z.size_inv,
        ),
    ] {
        if axis == 1 {
            fft_z2z_slabs_into(
                psi,
                fft_workspace,
                slab_size,
                stream,
                fft,
                FftDirection::Forward,
            )?;
        } else {
            fft_z2z_into(
                psi,
                fft_workspace,
                stream,
                fft,
                FftDirection::Forward,
            )?;
        }

        unsafe {
            let mut partials = workspace.partials_mut(3);
            stream
                .launch_builder(angular_momentum_axes)
                .arg(&*fft_workspace)
                .arg(momentum)
                .arg(positive_position)
                .arg(negative_position)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&grid.y.size_pow)
                .arg(&grid.z.size_pow)
                .arg(&axis)
                .arg(&weight)
                .launch(config)?;
        }
    }

    let [lx, ly, lz] = workspace.reduce::<3>(
        &general.reduce_sums,
        grid.dxdydz / norm_sqr,
        stream,
    )?;

    Ok((lx, ly, lz))
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MomentumQuantities {
    pub(super) norm_sqr: f64,
    pub(super) px: f64,
    pub(super) py: f64,
    pub(super) pz: f64,
    pub(super) px_sqr: f64,
    pub(super) py_sqr: f64,
    pub(super) pz_sqr: f64,
}

pub(super) fn momentum_quantities(
    psi: &CudaSlice<double2>,
    fft_workspace: &mut CudaSlice<double2>,
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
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
    let weight = grid.dxdydz * grid.grid_size_inv;
    unsafe {
        let mut partials = workspace.partials_mut(7);
        stream
            .launch_builder(momentum_quantities)
            .arg(&*fft_workspace)
            .arg(&grid_gpu.x.mom)
            .arg(&grid_gpu.y.mom)
            .arg(&grid_gpu.z.mom)
            .arg(&mut partials)
            .arg(&grid_size)
            .arg(&grid.y.size_pow)
            .arg(&grid.z.size_pow)
            .launch(config)?;
    }

    let quantities = workspace.reduce::<7>(reduce_sums, weight, stream)?;
    let [norm_sqr, px, py, pz, px_sqr, py_sqr, pz_sqr] = quantities;
    Ok(MomentumQuantities {
        norm_sqr,
        px,
        py,
        pz,
        px_sqr,
        py_sqr,
        pz_sqr,
    })
}
