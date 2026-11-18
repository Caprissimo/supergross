use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid2D, Grid2DGpu};
use crate::kernels::RotationKernels2D;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};

pub(super) fn apply_kinetic_operator(
    psi: &CudaSlice<double2>,
    workspace: &mut CudaSlice<double2>,
    grid: &Grid2D,
    grid_gpu: &Grid2DGpu,
    state: &StateGpu,
    kernel: &CudaFunction,
    mass_inv: f64,
) -> Result<()> {
    fft_z2z_into(
        psi,
        workspace,
        &state.stream,
        &grid_gpu.fft,
        FftDirection::Forward,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(kernel)
            .arg(&mut *workspace)
            .arg(&grid_gpu.x.mom)
            .arg(&grid_gpu.y.mom)
            .arg(&mass_inv)
            .arg(&grid.grid_size_inv)
            .arg(&grid.y.size_pow)
            .launch(state.launch_config)?;
    }

    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft,
        FftDirection::Inverse,
    )?;

    Ok(())
}

pub(super) fn apply_rotating_operator(
    psi: &mut CudaSlice<double2>,
    workspace: &mut CudaSlice<double2>,
    grid: &Grid2D,
    grid_gpu: &Grid2DGpu,
    state: &StateGpu,
    rotation: &RotationKernels2D,
    mass_inv: f64,
    omega: f64,
) -> Result<()> {
    fft_z2z_into(
        psi,
        workspace,
        &state.stream,
        &grid_gpu.fft_x,
        FftDirection::Forward,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(&rotation.apply_rotating_operator_x)
            .arg(&mut *workspace)
            .arg(&grid_gpu.x.mom)
            .arg(&grid_gpu.y.pos)
            .arg(&omega)
            .arg(&mass_inv)
            .arg(&grid.x.size_inv)
            .arg(&grid.y.size_pow)
            .launch(state.launch_config)?;
    }

    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft_x,
        FftDirection::Inverse,
    )?;
    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Forward,
    )?;
    fft_z2z_in_place(
        psi,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Forward,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(&rotation.add_rotating_operator_y)
            .arg(&mut *psi)
            .arg(&mut *workspace)
            .arg(&grid_gpu.x.pos)
            .arg(&grid_gpu.y.mom)
            .arg(&omega)
            .arg(&mass_inv)
            .arg(&grid.y.size_inv)
            .arg(&grid.y.size_pow)
            .launch(state.launch_config)?;
    }

    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Inverse,
    )?;
    fft_z2z_in_place(
        psi,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Inverse,
    )?;

    Ok(())
}
