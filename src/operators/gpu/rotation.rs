use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaFunction, CudaSlice, DeviceRepr, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid2D, Grid2DGpu};
use crate::numerics::fft_z2z_in_place;

pub(super) fn build_rotating_operator_2d<T: DeviceRepr>(
    grid: &Grid2D,
    grid_gpu: &Grid2DGpu,
    op: (&mut CudaSlice<T>, &mut CudaSlice<T>),
    step: f64,
    mass_inv: f64,
    omega: f64,
    state: &StateGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    unsafe {
        state
            .stream
            .launch_builder(kernel)
            .arg(&grid_gpu.x.pos)
            .arg(&grid_gpu.y.pos)
            .arg(&grid_gpu.x.mom)
            .arg(&grid_gpu.y.mom)
            .arg(op.0)
            .arg(op.1)
            .arg(&step)
            .arg(&omega)
            .arg(&mass_inv)
            .arg(&grid.x.size_inv)
            .arg(&grid.y.size_inv)
            .arg(&grid.y.size_pow)
            .launch(state.launch_config)?;
    }

    Ok(())
}

pub(crate) fn apply_rotating_step_2d<T: DeviceRepr, const N: usize>(
    mut psi: [&mut CudaSlice<double2>; N],
    grid: &Grid2DGpu,
    op_x: [&CudaSlice<T>; N],
    op_y: [&CudaSlice<T>; N],
    reverse: bool,
    state: &StateGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    let mut axes = [(&grid.fft_x, op_x), (&grid.fft_y, op_y)];
    if reverse {
        axes.reverse();
    }

    for (fft, ops) in axes {
        for component in &mut psi {
            fft_z2z_in_place(
                *component,
                &state.stream,
                fft,
                FftDirection::Forward,
            )?;
        }

        let mut launch = state.stream.launch_builder(kernel);
        for component in &mut psi {
            launch.arg(&mut **component);
        }
        for op in ops {
            launch.arg(op);
        }
        unsafe {
            launch.launch(state.launch_config)?;
        }

        for component in psi.iter_mut().rev() {
            fft_z2z_in_place(
                *component,
                &state.stream,
                fft,
                FftDirection::Inverse,
            )?;
        }
    }

    Ok(())
}
