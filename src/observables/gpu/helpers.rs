use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
    PushKernelArg,
};

use crate::condensate::gpu::StateGpu;
use crate::error::{Result, SuperGrossError};
use crate::kernels::GeneralKernels;
use crate::numerics::component_norm_sqr_unweighted_gpu;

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
                shared_mem_bytes: REDUCTION_BLOCK_SIZE / 32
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

pub(super) fn compute_residual_gpu(
    psi: &CudaSlice<double2>,
    h_psi: &mut CudaSlice<double2>,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    general: &GeneralKernels,
) -> Result<f64> {
    let unweighted_norm_sqr = target_unweighted_norm * target_unweighted_norm;

    let workspace = &mut state.reduction_workspace;
    let config = workspace.launch_config;
    let grid_size = psi.len() as u32;
    let mut partials = workspace.partials_mut(2);
    // ||Hpsi||^2 and Re<Hpsi|psi>
    unsafe {
        state
            .stream
            .launch_builder(&general.h_psi_norm_sqr_and_overlap_partials)
            .arg(psi)
            .arg(&*h_psi)
            .arg(&mut partials)
            .arg(&grid_size)
            .launch(config)?;
    }
    let h_psi_norm_sqr_and_overlap = workspace.reduce_on_device::<2>(
        &general.reduce_sums,
        1.0,
        &state.stream,
    )?;

    // Hpsi - mu psi
    unsafe {
        state
            .stream
            .launch_builder(&general.subtract_chemical_potential)
            .arg(psi)
            .arg(&mut *h_psi)
            .arg(&unweighted_norm_sqr)
            .arg(&h_psi_norm_sqr_and_overlap)
            .arg(&mut state.residual)
            .launch(state.launch_config)?;
    }

    // ||Hpsi - mu psi||^2
    let residual_norm_sqr = component_norm_sqr_unweighted_gpu(
        h_psi,
        workspace,
        &state.stream,
        general,
    )?;

    // ||Hpsi - mu psi|| / ||Hpsi||
    unsafe {
        state
            .stream
            .launch_builder(&general.relative_residual)
            .arg(&residual_norm_sqr)
            .arg(&mut state.residual)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    let mut residual = [0.0_f64];
    state
        .stream
        .memcpy_dtoh(&state.residual, &mut residual[..])?;

    if !residual[0].is_finite() {
        return Err(SuperGrossError::ResidualComputationFailed {
            reason: "computed residual is not finite",
        });
    }

    Ok(residual[0])
}
