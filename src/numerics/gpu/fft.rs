use std::sync::Arc;

use cudarc::cufft::{
    CudaFft, FftDirection, result as cufft_result, sys, sys::double2,
};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
};

use super::transpose::transpose_into;
use crate::error::Result;
use crate::grid::Grid3DGpu;

pub(crate) fn fft_into_gpu(
    input: &impl DevicePtr<double2>,
    output: &mut impl DevicePtrMut<double2>,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
) -> Result<()> {
    stream.context().bind_to_thread()?;
    let (input, _input_guard) = input.device_ptr(stream);
    let (output, _output_guard) = output.device_ptr_mut(stream);

    unsafe {
        cufft_result::exec_z2z(
            fft.handle(),
            input as *mut sys::cufftDoubleComplex,
            output as *mut sys::cufftDoubleComplex,
            FftDirection::Forward as i32,
        )?;
    }

    Ok(())
}

pub(crate) fn fft_inplace_gpu(
    data: &mut impl DevicePtrMut<double2>,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
) -> Result<()> {
    execute_inplace(data, stream, fft, FftDirection::Forward)
}

pub(crate) fn ifft_inplace_gpu(
    data: &mut impl DevicePtrMut<double2>,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
) -> Result<()> {
    execute_inplace(data, stream, fft, FftDirection::Inverse)
}

pub(crate) fn fft_3dy_transpose_into_gpu(
    input: &CudaSlice<double2>,
    output: &mut CudaSlice<double2>,
    stream: &Arc<CudaStream>,
    grid: &Grid3DGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    transpose_into(
        input,
        output,
        (grid.x.pos.len(), grid.y.pos.len(), grid.z.pos.len()),
        stream,
        kernel,
    )?;
    fft_inplace_gpu(output, stream, &grid.fft_y)
}

pub(crate) fn ifft_3dy_transpose_into_gpu(
    input: &mut CudaSlice<double2>,
    output: &mut CudaSlice<double2>,
    stream: &Arc<CudaStream>,
    grid: &Grid3DGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    ifft_inplace_gpu(input, stream, &grid.fft_y)?;
    transpose_into(
        input,
        output,
        (grid.x.pos.len(), grid.z.pos.len(), grid.y.pos.len()),
        stream,
        kernel,
    )
}

fn execute_inplace(
    data: &mut impl DevicePtrMut<double2>,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
    direction: FftDirection,
) -> Result<()> {
    stream.context().bind_to_thread()?;
    let (ptr, _guard) = data.device_ptr_mut(stream);

    unsafe {
        cufft_result::exec_z2z(
            fft.handle(),
            ptr as *mut sys::cufftDoubleComplex,
            ptr as *mut sys::cufftDoubleComplex,
            direction as i32,
        )?;
    }

    Ok(())
}
