use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream, CudaView, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::kernels::GeneralKernels;
use crate::observables::ReductionWorkspace;

pub(crate) fn component_norm_sqr_unweighted_gpu<'a>(
    psi: &CudaSlice<double2>,
    workspace: &'a mut ReductionWorkspace,
    stream: &Arc<CudaStream>,
    general: &GeneralKernels,
) -> Result<CudaView<'a, f64>> {
    let config = workspace.launch_config;
    let grid_size = psi.len() as u32;
    let mut partials = workspace.partials_mut(1);
    unsafe {
        stream
            .launch_builder(&general.norm_sqr_partials)
            .arg(psi)
            .arg(&mut partials)
            .arg(&grid_size)
            .launch(config)?;
    }

    workspace.reduce_on_device::<1>(&general.reduce_sums, 1.0, stream)
}

pub(crate) fn normalize_component_gpu(
    psi: &mut CudaSlice<double2>,
    target_unweighted_norm: f64,
    state: &mut StateGpu,
    general: &GeneralKernels,
) -> Result<()> {
    let norm_sqr = component_norm_sqr_unweighted_gpu(
        psi,
        &mut state.reduction_workspace,
        &state.stream,
        general,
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
