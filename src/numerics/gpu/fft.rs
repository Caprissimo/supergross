use std::sync::Arc;

use cudarc::cufft::{
    CudaFft, FftDirection, result as cufft_result, sys, sys::double2,
};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

use crate::error::Result;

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

pub(crate) fn fft_z2z_slabs_into(
    input: &CudaSlice<double2>,
    output: &mut CudaSlice<double2>,
    slab_size: usize,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
    direction: FftDirection,
) -> Result<()> {
    for start in (0..input.len()).step_by(slab_size) {
        let slab = start..start + slab_size;
        fft_z2z_into(
            &input.slice(slab.clone()),
            &mut output.slice_mut(slab),
            stream,
            fft,
            direction,
        )?;
    }

    Ok(())
}

pub(crate) fn fft_z2z_slabs_in_place(
    data: &mut CudaSlice<double2>,
    slab_size: usize,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
    direction: FftDirection,
) -> Result<()> {
    for start in (0..data.len()).step_by(slab_size) {
        fft_z2z_in_place(
            &mut data.slice_mut(start..start + slab_size),
            stream,
            fft,
            direction,
        )?;
    }

    Ok(())
}
