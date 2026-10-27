use std::sync::Arc;

use cudarc::cublas::sys as cublas_sys;
use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    LaunchConfig, PushKernelArg,
};

use crate::condensate::gpu::StateGpu;
use crate::error::{Result, SupergrossError};
use crate::numerics::component_norm_unweighted_gpu;

// Quantities are unweighted and unnormalized throughout
// residual_quantities: ||Hpsi||, <psi|Hpsi>, ||Hpsi - mu psi||, residual.
pub(crate) struct ResidualQuantities {
    residual_quantities: CudaSlice<f64>,
}

impl ResidualQuantities {
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            residual_quantities: stream.alloc_zeros(4)?,
        })
    }

    pub(crate) fn h_psi_norm_mut(&mut self) -> CudaViewMut<'_, f64> {
        self.residual_quantities.slice_mut(0..1)
    }

    pub(crate) fn overlap_mut(&mut self) -> CudaViewMut<'_, f64> {
        self.residual_quantities.slice_mut(1..2)
    }

    pub(crate) fn residual_norm_mut(&mut self) -> CudaViewMut<'_, f64> {
        self.residual_quantities.slice_mut(2..3)
    }

    pub(crate) fn residual(&self) -> CudaView<'_, f64> {
        self.residual_quantities.slice(3..4)
    }
}

pub(super) fn compute_residual_gpu(
    psi: &CudaSlice<double2>,
    h_psi: &mut CudaSlice<double2>,
    unweighted_norm: &CudaView<'_, f64>,
    state: &mut StateGpu,
) -> Result<f64> {
    let n = psi.len();

    // ||Hpsi||
    component_norm_unweighted_gpu(
        h_psi,
        &mut state.residual_quantities.h_psi_norm_mut(),
        n as i32,
        &state.stream,
        &state.blas,
    )?;

    {
        let (psi_ptr, _psi_guard) = psi.device_ptr(&state.stream);
        let (h_psi_ptr, _h_psi_guard) = h_psi.device_ptr(&state.stream);
        let mut overlap = state.residual_quantities.overlap_mut();
        let (overlap_ptr, _overlap_guard) =
            overlap.device_ptr_mut(&state.stream);

        // <psi|Hpsi>
        unsafe {
            cublas_sys::cublasDdot_v2_64(
                *state.blas.handle(),
                2 * psi.len() as i64,
                psi_ptr as *const f64,
                1,
                h_psi_ptr as *const f64,
                1,
                overlap_ptr as *mut f64,
            )
            .result()?;
        }
    }

    // Hpsi - mu psi
    unsafe {
        state
            .stream
            .launch_builder(&state.kernels.subtract_chemical_potential)
            .arg(psi)
            .arg(&mut *h_psi)
            .arg(unweighted_norm)
            .arg(&state.residual_quantities.residual_quantities)
            .launch(state.launch_config)?;
    }

    // ||Hpsi - mu psi||
    component_norm_unweighted_gpu(
        h_psi,
        &mut state.residual_quantities.residual_norm_mut(),
        n as i32,
        &state.stream,
        &state.blas,
    )?;

    // ||Hpsi - mu psi|| / ||Hpsi||
    unsafe {
        state
            .stream
            .launch_builder(&state.kernels.relative_residual)
            .arg(unweighted_norm)
            .arg(&mut state.residual_quantities.residual_quantities)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    let mut residual = [0.0_f64];
    state.stream.memcpy_dtoh(
        &state.residual_quantities.residual(),
        &mut residual[..],
    )?;

    if !residual[0].is_finite() {
        return Err(SupergrossError::ResidualComputationFailed {
            reason: "computed residual is not finite",
        });
    }

    Ok(residual[0])
}
