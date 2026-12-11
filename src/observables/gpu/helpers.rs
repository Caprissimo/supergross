use std::sync::Arc;

use cudarc::cublas::sys as cublas_sys;
use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr,
    DevicePtrMut, LaunchConfig, PushKernelArg,
};

use crate::condensate::gpu::StateGpu;
use crate::error::{Result, SuperGrossError};
use crate::kernels::GeneralKernels;
use crate::numerics::component_norm_unweighted_gpu;

const REDUCTION_BLOCK_SIZE: u32 = 256;
const REDUCTION_MAX_BLOCKS: u32 = 1024;

pub(crate) struct ReductionWorkspace {
    partials: CudaSlice<f64>,
    results: CudaSlice<f64>,
    pub(crate) launch_config: LaunchConfig,
}

impl ReductionWorkspace {
    pub(crate) fn new(
        grid_size: u32,
        quantity_capacity: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let blocks = grid_size
            .div_ceil(REDUCTION_BLOCK_SIZE)
            .min(REDUCTION_MAX_BLOCKS);
        Ok(Self {
            partials: stream
                .alloc_zeros(quantity_capacity * blocks as usize)?,
            results: stream.alloc_zeros(quantity_capacity)?,
            launch_config: LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (REDUCTION_BLOCK_SIZE, 1, 1),
                shared_mem_bytes: REDUCTION_BLOCK_SIZE
                    * size_of::<f64>() as u32,
            },
        })
    }

    pub(crate) fn partials_mut(
        &mut self,
        quantities: usize,
    ) -> CudaViewMut<'_, f64> {
        self.partials
            .slice_mut(0..quantities * self.launch_config.grid_dim.0 as usize)
    }

    pub(crate) fn reduce_on_device<const QUANTITY_COUNT: usize>(
        &mut self,
        kernel: &CudaFunction,
        measure: f64,
        stream: &Arc<CudaStream>,
    ) -> Result<CudaView<'_, f64>> {
        let blocks = self.launch_config.grid_dim.0;
        let mut results = self.results.slice_mut(0..QUANTITY_COUNT);
        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&self.partials)
                .arg(&mut results)
                .arg(&blocks)
                .arg(&measure)
                .launch(LaunchConfig {
                    grid_dim: (QUANTITY_COUNT as u32, 1, 1),
                    ..self.launch_config
                })?;
        }

        Ok(self.results.slice(0..QUANTITY_COUNT))
    }

    pub(crate) fn reduce<const QUANTITY_COUNT: usize>(
        &mut self,
        kernel: &CudaFunction,
        measure: f64,
        stream: &Arc<CudaStream>,
    ) -> Result<[f64; QUANTITY_COUNT]> {
        let results =
            self.reduce_on_device::<QUANTITY_COUNT>(kernel, measure, stream)?;
        let mut quantities = [0.0; QUANTITY_COUNT];
        stream.memcpy_dtoh(&results, &mut quantities)?;

        Ok(quantities)
    }
}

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
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    general: &GeneralKernels,
) -> Result<f64> {
    let unweighted_norm_sqr = target_unweighted_norm * target_unweighted_norm;

    // ||Hpsi||
    component_norm_unweighted_gpu(
        h_psi,
        &mut state.residual_quantities.h_psi_norm_mut(),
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
            .launch_builder(&general.subtract_chemical_potential)
            .arg(psi)
            .arg(&mut *h_psi)
            .arg(&unweighted_norm_sqr)
            .arg(&state.residual_quantities.residual_quantities)
            .launch(state.launch_config)?;
    }

    // ||Hpsi - mu psi||
    component_norm_unweighted_gpu(
        h_psi,
        &mut state.residual_quantities.residual_norm_mut(),
        &state.stream,
        &state.blas,
    )?;

    // ||Hpsi - mu psi|| / ||Hpsi||
    unsafe {
        state
            .stream
            .launch_builder(&general.relative_residual)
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
        return Err(SuperGrossError::ResidualComputationFailed {
            reason: "computed residual is not finite",
        });
    }

    Ok(residual[0])
}
