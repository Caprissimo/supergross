use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;

pub(crate) fn build_kinetic_operator_1d(
    p: &CudaSlice<f64>,
    operator: &mut CudaSlice<f64>,
    step: f64,
    mass_inv: f64,
    velocity: f64,
    grid_size_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    let config = StateGpu::launch_config(p.len() as u32);
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(p)
            .arg(operator)
            .arg(&step)
            .arg(&mass_inv)
            .arg(&velocity)
            .arg(&grid_size_inv)
            .launch(config)?;
    }

    Ok(())
}

pub(crate) fn build_kinetic_operator_2d(
    p: (&CudaSlice<f64>, &CudaSlice<f64>),
    operator: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
    step: f64,
    mass_inv: f64,
    grid_size_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    build_kinetic_operator_1d(
        p.0,
        operator.0,
        step,
        mass_inv,
        0.0,
        grid_size_inv,
        stream,
        kernel,
    )?;
    build_kinetic_operator_1d(
        p.1, operator.1, step, mass_inv, 0.0, 1.0, stream, kernel,
    )
}

pub(crate) fn build_kinetic_operator_3d(
    p: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
    operator: (
        &mut CudaSlice<f64>,
        &mut CudaSlice<f64>,
        &mut CudaSlice<f64>,
    ),
    step: f64,
    mass_inv: f64,
    grid_size_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    build_kinetic_operator_1d(
        p.0,
        operator.0,
        step,
        mass_inv,
        0.0,
        grid_size_inv,
        stream,
        kernel,
    )?;
    build_kinetic_operator_1d(
        p.1, operator.1, step, mass_inv, 0.0, 1.0, stream, kernel,
    )?;
    build_kinetic_operator_1d(
        p.2, operator.2, step, mass_inv, 0.0, 1.0, stream, kernel,
    )
}

pub(crate) fn build_kinetic_operator_complex_1d(
    p: &CudaSlice<f64>,
    operator: &mut CudaSlice<double2>,
    step: f64,
    mass_inv: f64,
    velocity: f64,
    grid_size_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    let config = StateGpu::launch_config(p.len() as u32);
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(p)
            .arg(operator)
            .arg(&step)
            .arg(&mass_inv)
            .arg(&velocity)
            .arg(&grid_size_inv)
            .launch(config)?;
    }

    Ok(())
}

pub(crate) fn build_kinetic_operator_complex_2d(
    p: (&CudaSlice<f64>, &CudaSlice<f64>),
    operator: (&mut CudaSlice<double2>, &mut CudaSlice<double2>),
    step: f64,
    mass_inv: f64,
    grid_size_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    build_kinetic_operator_complex_1d(
        p.0,
        operator.0,
        step,
        mass_inv,
        0.0,
        grid_size_inv,
        stream,
        kernel,
    )?;
    build_kinetic_operator_complex_1d(
        p.1, operator.1, step, mass_inv, 0.0, 1.0, stream, kernel,
    )
}

pub(crate) fn build_kinetic_operator_complex_3d(
    p: (&CudaSlice<f64>, &CudaSlice<f64>, &CudaSlice<f64>),
    operator: (
        &mut CudaSlice<double2>,
        &mut CudaSlice<double2>,
        &mut CudaSlice<double2>,
    ),
    step: f64,
    mass_inv: f64,
    grid_size_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    build_kinetic_operator_complex_1d(
        p.0,
        operator.0,
        step,
        mass_inv,
        0.0,
        grid_size_inv,
        stream,
        kernel,
    )?;
    build_kinetic_operator_complex_1d(
        p.1, operator.1, step, mass_inv, 0.0, 1.0, stream, kernel,
    )?;
    build_kinetic_operator_complex_1d(
        p.2, operator.2, step, mass_inv, 0.0, 1.0, stream, kernel,
    )
}
