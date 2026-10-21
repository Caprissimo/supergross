use std::sync::Arc;

use cudarc::cublas::sys as cublas_sys;
use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    LaunchConfig, PushKernelArg,
};

use crate::condensate::gpu::GpuExecution;
use crate::error::Result;

use super::component_norm_unweighted_gpu;

// Quantities are unweighted and unnormalized throughout
// scalars: ||Hpsi||, <psi|Hpsi>, ||Hpsi - mu psi||, residual.
pub(crate) struct ResidualWorkspaceGpu {
    scalars: CudaSlice<f64>,
}

impl ResidualWorkspaceGpu {
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            scalars: stream.alloc_zeros(4)?,
        })
    }

    pub(crate) fn h_psi_norm_mut(&mut self) -> CudaViewMut<'_, f64> {
        self.scalars.slice_mut(0..1)
    }

    pub(crate) fn overlap_mut(&mut self) -> CudaViewMut<'_, f64> {
        self.scalars.slice_mut(1..2)
    }

    pub(crate) fn residual_norm_mut(&mut self) -> CudaViewMut<'_, f64> {
        self.scalars.slice_mut(2..3)
    }

    pub(crate) fn residual(&self) -> CudaView<'_, f64> {
        self.scalars.slice(3..4)
    }
}

pub(crate) fn compute_residual_gpu(
    psi: &CudaSlice<double2>,
    h_psi: &mut CudaSlice<double2>,
    unweighted_norm: &CudaView<'_, f64>,
    workspace: &mut ResidualWorkspaceGpu,
    exec: &GpuExecution,
) -> Result<()> {
    let n = psi.len();

    // ||Hpsi||
    component_norm_unweighted_gpu(
        h_psi,
        &mut workspace.h_psi_norm_mut(),
        n as i32,
        &exec.stream,
        &exec.blas,
    )?;

    {
        let (psi_ptr, _psi_guard) = psi.device_ptr(&exec.stream);
        let (h_psi_ptr, _h_psi_guard) = h_psi.device_ptr(&exec.stream);
        let mut overlap = workspace.overlap_mut();
        let (overlap_ptr, _overlap_guard) =
            overlap.device_ptr_mut(&exec.stream);

        // <psi|Hpsi>
        unsafe {
            cublas_sys::cublasDdot_v2_64(
                *exec.blas.handle(),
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

    let threads = 256u32.min(n as u32);
    let blocks = (n as u32 + threads - 1) / threads;
    let config = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };

    // Hpsi - mu psi
    unsafe {
        exec.stream
            .launch_builder(&exec.kernels.subtract_chemical_potential)
            .arg(psi)
            .arg(&mut *h_psi)
            .arg(unweighted_norm)
            .arg(&workspace.scalars)
            .launch(config)?;
    }

    // ||Hpsi - mu psi||
    component_norm_unweighted_gpu(
        h_psi,
        &mut workspace.residual_norm_mut(),
        n as i32,
        &exec.stream,
        &exec.blas,
    )?;

    // ||Hpsi - mu psi|| / ||Hpsi||
    unsafe {
        exec.stream
            .launch_builder(&exec.kernels.relative_residual)
            .arg(unweighted_norm)
            .arg(&mut workspace.scalars)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    Ok(())
}
