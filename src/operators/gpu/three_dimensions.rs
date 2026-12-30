use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaFunction, CudaSlice, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::kernels::RotationKernels3D;
use crate::numerics::{
    fft_3dy_transpose_into_gpu, fft_inplace_gpu, fft_into_gpu,
    ifft_3dy_transpose_into_gpu, ifft_inplace_gpu,
};

pub(super) fn apply_kinetic_operator(
    psi: &CudaSlice<double2>,
    workspace: &mut CudaSlice<double2>,
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
    state: &StateGpu,
    kernel: &CudaFunction,
    mass_inv: f64,
) -> Result<()> {
    fft_into_gpu(psi, workspace, &state.stream, &grid_gpu.fft)?;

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

    ifft_inplace_gpu(workspace, &state.stream, &grid_gpu.fft)?;

    Ok(())
}

pub(super) fn apply_rotating_operator(
    psi: &mut CudaSlice<double2>,
    workspace: &mut CudaSlice<double2>,
    workspace_2: &mut CudaSlice<double2>,
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
    state: &StateGpu,
    rotation: &RotationKernels3D,
    transpose_yz: &CudaFunction,
    mass_inv: f64,
    (omega_x, omega_y, omega_z): (f64, f64, f64),
) -> Result<()> {
    fft_into_gpu(psi, workspace, &state.stream, &grid_gpu.fft_x)?;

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

    ifft_inplace_gpu(workspace, &state.stream, &grid_gpu.fft_x)?;
    fft_3dy_transpose_into_gpu(
        workspace,
        workspace_2,
        &state.stream,
        grid_gpu,
        transpose_yz,
    )?;
    fft_3dy_transpose_into_gpu(
        psi,
        workspace,
        &state.stream,
        grid_gpu,
        transpose_yz,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(&rotation.add_rotating_operator_y)
            .arg(&mut *workspace)
            .arg(&mut *workspace_2)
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

    ifft_3dy_transpose_into_gpu(
        workspace,
        psi,
        &state.stream,
        grid_gpu,
        transpose_yz,
    )?;
    ifft_3dy_transpose_into_gpu(
        workspace_2,
        workspace,
        &state.stream,
        grid_gpu,
        transpose_yz,
    )?;
    fft_inplace_gpu(workspace, &state.stream, &grid_gpu.fft_z)?;
    fft_inplace_gpu(psi, &state.stream, &grid_gpu.fft_z)?;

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

    ifft_inplace_gpu(workspace, &state.stream, &grid_gpu.fft_z)?;
    ifft_inplace_gpu(psi, &state.stream, &grid_gpu.fft_z)?;

    Ok(())
}
