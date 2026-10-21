use std::sync::Arc;

use cudarc::cublas::{CudaBlas, sys as cublas_sys};
use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};

use crate::error::Result;

// Computes the unweighted norm = sqrt(sum |psi|²) = sqrt(||psi||^2 / measure)
// psi is thus normalized by a multiplication of the factor
// target_unweighted_norm / unweighted_norm, where
// target_unweighted_norm = sqrt(normalization / measure)
pub(crate) fn component_norm_unweighted_gpu(
    psi: &CudaSlice<double2>,
    unweighted_norm: &mut impl DevicePtrMut<f64>,
    n: i32,
    stream: &Arc<CudaStream>,
    blas: &CudaBlas,
) -> Result<()> {
    stream.context().bind_to_thread()?;
    let (psi_ptr, _psi_guard) = psi.device_ptr(stream);
    let (norm_ptr, _norm_guard) = unweighted_norm.device_ptr_mut(stream);
    unsafe {
        cublas_sys::cublasDznrm2_v2(
            *blas.handle(),
            n,
            psi_ptr as *const cublas_sys::cuDoubleComplex,
            1,
            norm_ptr as *mut f64,
        )
        .result()?;
    }

    Ok(())
}

pub(crate) fn normalize_component_with(
    psi: &mut CudaSlice<double2>,
    unweighted_norm: &CudaSlice<f64>,
    target_unweighted_norm: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    config: LaunchConfig,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(psi)
            .arg(unweighted_norm)
            .arg(&target_unweighted_norm)
            .launch(config)?;
    }

    Ok(())
}
