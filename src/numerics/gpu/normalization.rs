use std::sync::Arc;

use cudarc::cublas::{CudaBlas, sys as cublas_sys};
use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaSlice, CudaStream, DevicePtr, DevicePtrMut, PushKernelArg,
};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::kernels::GeneralKernels;

// Computes the unweighted norm = sqrt(sum |psi|²) = sqrt(||psi||^2 / measure)
// psi is thus normalized by a multiplication of the factor
// target_unweighted_norm / unweighted_norm, where
// target_unweighted_norm = sqrt(normalization / measure)
pub(crate) fn component_norm_unweighted_gpu(
    psi: &CudaSlice<double2>,
    unweighted_norm: &mut impl DevicePtrMut<f64>,
    stream: &Arc<CudaStream>,
    blas: &CudaBlas,
) -> Result<()> {
    stream.context().bind_to_thread()?;
    let (psi_ptr, _psi_guard) = psi.device_ptr(stream);
    let (norm_ptr, _norm_guard) = unweighted_norm.device_ptr_mut(stream);
    unsafe {
        cublas_sys::cublasDznrm2_v2(
            *blas.handle(),
            psi.len() as i32,
            psi_ptr as *const cublas_sys::cuDoubleComplex,
            1,
            norm_ptr as *mut f64,
        )
        .result()?;
    }

    Ok(())
}

pub(crate) fn normalize_component_gpu(
    psi: &mut CudaSlice<double2>,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    general: &GeneralKernels,
) -> Result<()> {
    let workspace = &mut state.reduction_workspace;
    let config = workspace.launch_config;
    let grid_size = psi.len() as u32;
    unsafe {
        state
            .stream
            .launch_builder(&general.norm_sqr_partials)
            .arg(&*psi)
            .arg(&mut workspace.partials_mut(1))
            .arg(&grid_size)
            .launch(config)?;
    }

    let norm_sqr = workspace.reduce_on_device::<1>(
        &general.reduce_sums,
        1.0,
        &state.stream,
    )?;

    unsafe {
        state
            .stream
            .launch_builder(&general.normalize_component)
            .arg(psi)
            .arg(&norm_sqr)
            .arg(&target_unweighted_norm)
            .arg(&mut state.normalization_error)
            .launch(state.launch_config)?;
    }

    Ok(())
}
