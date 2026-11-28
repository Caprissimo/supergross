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

pub(crate) fn fft_z2z_into(
    input: &impl DevicePtr<double2>,
    output: &mut impl DevicePtrMut<double2>,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
    direction: FftDirection,
) -> Result<()> {
    stream.context().bind_to_thread()?;
    let (input, _input_guard) = input.device_ptr(stream);
    let (output, _output_guard) = output.device_ptr_mut(stream);

    unsafe {
        cufft_result::exec_z2z(
            fft.handle(),
            input as *mut sys::cufftDoubleComplex,
            output as *mut sys::cufftDoubleComplex,
            direction as i32,
        )?;
    }

    Ok(())
}

pub(crate) fn fft_z2z_in_place(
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

pub(crate) fn fft_y_forward_into(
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
    fft_z2z_in_place(output, stream, &grid.fft_y, FftDirection::Forward)
}

pub(crate) fn fft_y_inverse_transposed_into(
    input: &mut CudaSlice<double2>,
    output: &mut CudaSlice<double2>,
    stream: &Arc<CudaStream>,
    grid: &Grid3DGpu,
    kernel: &CudaFunction,
) -> Result<()> {
    fft_z2z_in_place(input, stream, &grid.fft_y, FftDirection::Inverse)?;
    transpose_into(
        input,
        output,
        (grid.x.pos.len(), grid.z.pos.len(), grid.y.pos.len()),
        stream,
        kernel,
    )
}
