use std::sync::Arc;

use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DeviceRepr, PushKernelArg,
    ValidAsZeroBits,
};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{AxisGpu, Grid2D, Grid2DGpu, Grid3D, Grid3DGpu};
use crate::numerics::{
    fft_y_forward_into, fft_y_inverse_transposed_into, fft_z2z_in_place,
};

pub(crate) struct RotatingOperator3D<T> {
    pub(crate) xy: (CudaSlice<T>, CudaSlice<T>),
    pub(crate) xz: (CudaSlice<T>, CudaSlice<T>),
    pub(crate) yz: (CudaSlice<T>, CudaSlice<T>),
}

impl<T: DeviceRepr + ValidAsZeroBits> RotatingOperator3D<T> {
    pub(crate) fn new(grid: &Grid3D, stream: &Arc<CudaStream>) -> Result<Self> {
        let plane = |len| -> Result<_> {
            Ok((stream.alloc_zeros(len)?, stream.alloc_zeros(len)?))
        };

        Ok(Self {
            xy: plane(grid.x.size * grid.y.size)?,
            xz: plane(grid.x.size * grid.z.size)?,
            yz: plane(grid.y.size * grid.z.size)?,
        })
    }
}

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
    build_plane(
        (&grid_gpu.x, &grid_gpu.y),
        op,
        step,
        mass_inv,
        omega,
        (grid.x.size_inv, grid.y.size_inv),
        0,
        state,
        kernel,
    )
}

pub(super) fn build_rotating_operator_3d<T: DeviceRepr>(
    grid: &Grid3D,
    grid_gpu: &Grid3DGpu,
    op: &mut RotatingOperator3D<T>,
    step: f64,
    mass_inv: f64,
    (wx, wy, wz): (f64, f64, f64),
    op_omega: Option<(f64, f64, f64)>,
    state: &StateGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    let half_mass_inv = 0.5 * mass_inv;
    // Include cuFFT normalization 1/N_i in 3 of the 6 different operators
    if op_omega.is_none_or(|w| w.2 != wz) {
        build_plane(
            (&grid_gpu.x, &grid_gpu.y),
            (&mut op.xy.0, &mut op.xy.1),
            step,
            half_mass_inv,
            wz,
            (grid.x.size_inv, grid.y.size_inv),
            0,
            state,
            kernel,
        )?;
    }
    if op_omega.is_none_or(|w| w.1 != wy) {
        build_plane(
            (&grid_gpu.x, &grid_gpu.z),
            (&mut op.xz.0, &mut op.xz.1),
            step,
            half_mass_inv,
            -wy,
            (1.0, grid.z.size_inv),
            0,
            state,
            kernel,
        )?;
    }
    if op_omega.is_none_or(|w| w.0 != wx) {
        build_plane(
            (&grid_gpu.y, &grid_gpu.z),
            (&mut op.yz.0, &mut op.yz.1),
            step,
            half_mass_inv,
            wx,
            (1.0, 1.0),
            grid.y.size as u32,
            state,
            kernel,
        )?;
    }

    Ok(())
}

fn build_plane<T: DeviceRepr>(
    (a, b): (&AxisGpu, &AxisGpu),
    op: (&mut CudaSlice<T>, &mut CudaSlice<T>),
    step: f64,
    mass_inv: f64,
    omega: f64,
    (scale_a, scale_b): (f64, f64),
    transpose_stride: u32,
    state: &StateGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    let config = StateGpu::launch_config(op.0.len() as u32);
    let size_b_pow = b.pos.len().trailing_zeros();
    unsafe {
        state
            .stream
            .launch_builder(kernel)
            .arg(&a.pos)
            .arg(&b.pos)
            .arg(&a.mom)
            .arg(&b.mom)
            .arg(op.0)
            .arg(op.1)
            .arg(&step)
            .arg(&omega)
            .arg(&mass_inv)
            .arg(&scale_a)
            .arg(&scale_b)
            .arg(&size_b_pow)
            .arg(&transpose_stride)
            .launch(config)?;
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

pub(crate) fn apply_rotating_step_3d<'a, T: DeviceRepr, const N: usize>(
    mut psi: [&'a mut CudaSlice<double2>; N],
    mut workspace: &'a mut CudaSlice<double2>,
    grid: &Grid3DGpu,
    ops: [&RotatingOperator3D<T>; N],
    reverse: bool,
    state: &StateGpu,
    [kernel_x, kernel_y, kernel_z]: [&CudaFunction; 3],
    transpose_yz: &CudaFunction,
) -> Result<()> {
    let size_y_pow = grid.y.pos.len().trailing_zeros();
    let size_z_pow = grid.z.pos.len().trailing_zeros();
    let mut axes = [
        (
            Some(&grid.fft_x),
            kernel_x,
            ops.map(|op| (&op.xy.0, &op.xz.0)),
        ),
        (None, kernel_y, ops.map(|op| (&op.xy.1, &op.yz.0))),
        (
            Some(&grid.fft_z),
            kernel_z,
            ops.map(|op| (&op.xz.1, &op.yz.1)),
        ),
    ];
    if reverse {
        axes.reverse();
    }

    for (fft, kernel, factors) in axes {
        for component in &mut psi {
            if let Some(fft) = fft {
                fft_z2z_in_place(
                    *component,
                    &state.stream,
                    fft,
                    FftDirection::Forward,
                )?;
            } else {
                fft_y_forward_into(
                    component,
                    workspace,
                    &state.stream,
                    grid,
                    transpose_yz,
                )?;
                // Use c1 memory as workspace for c2:
                // c1 -> ws2
                // c2 -> c1
                std::mem::swap(component, &mut workspace);
            }
        }

        let mut launch = state.stream.launch_builder(kernel);
        for component in &mut psi {
            launch.arg(&mut **component);
        }
        for (a, b) in factors {
            launch.arg(a).arg(b);
        }
        unsafe {
            launch
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(state.launch_config)?;
        }

        for component in psi.iter_mut().rev() {
            if let Some(fft) = fft {
                fft_z2z_in_place(
                    *component,
                    &state.stream,
                    fft,
                    FftDirection::Inverse,
                )?;
            } else {
                fft_y_inverse_transposed_into(
                    component,
                    workspace,
                    &state.stream,
                    grid,
                    transpose_yz,
                )?;
                // Restore memory in reverse order
                std::mem::swap(component, &mut workspace);
            }
        }
    }

    Ok(())
}
