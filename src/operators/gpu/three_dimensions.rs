use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::kernels::RotationKernels3D;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into, fft_z2z_slabs_in_place};

pub(super) fn apply_kinetic_operator(
    psi: &CudaSlice<double2>,
    workspace: &mut CudaSlice<double2>,
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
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
            .arg(&grid_gpu.z.mom)
            .arg(&mass_inv)
            .arg(&grid.grid_size_inv)
            .arg(&grid.y.size_pow)
            .arg(&grid.z.size_pow)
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
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
    state: &StateGpu,
    rotation: &RotationKernels3D,
    mass_inv: f64,
    (omega_x, omega_y, omega_z): (f64, f64, f64),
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
            .arg(&grid_gpu.z.pos)
            .arg(&omega_y)
            .arg(&omega_z)
            .arg(&mass_inv)
            .arg(&grid.x.size_inv)
            .arg(&grid.y.size_pow)
            .arg(&grid.z.size_pow)
            .launch(state.launch_config)?;
    }

    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft_x,
        FftDirection::Inverse,
    )?;
    fft_z2z_slabs_in_place(
        workspace,
        grid.y.size * grid.z.size,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Forward,
    )?;
    fft_z2z_slabs_in_place(
        psi,
        grid.y.size * grid.z.size,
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
            .arg(&grid_gpu.z.pos)
            .arg(&omega_x)
            .arg(&omega_z)
            .arg(&mass_inv)
            .arg(&grid.y.size_inv)
            .arg(&grid.y.size_pow)
            .arg(&grid.z.size_pow)
            .launch(state.launch_config)?;
    }

    fft_z2z_slabs_in_place(
        workspace,
        grid.y.size * grid.z.size,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Inverse,
    )?;
    fft_z2z_slabs_in_place(
        psi,
        grid.y.size * grid.z.size,
        &state.stream,
        &grid_gpu.fft_y,
        FftDirection::Inverse,
    )?;
    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft_z,
        FftDirection::Forward,
    )?;
    fft_z2z_in_place(
        psi,
        &state.stream,
        &grid_gpu.fft_z,
        FftDirection::Forward,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(&rotation.add_rotating_operator_z)
            .arg(&mut *psi)
            .arg(&mut *workspace)
            .arg(&grid_gpu.x.pos)
            .arg(&grid_gpu.y.pos)
            .arg(&grid_gpu.z.mom)
            .arg(&omega_x)
            .arg(&omega_y)
            .arg(&mass_inv)
            .arg(&grid.z.size_inv)
            .arg(&grid.y.size_pow)
            .arg(&grid.z.size_pow)
            .launch(state.launch_config)?;
    }

    fft_z2z_in_place(
        workspace,
        &state.stream,
        &grid_gpu.fft_z,
        FftDirection::Inverse,
    )?;
    fft_z2z_in_place(
        psi,
        &state.stream,
        &grid_gpu.fft_z,
        FftDirection::Inverse,
    )?;

    Ok(())
}
