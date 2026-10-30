use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::gpu::StateGpu;
use crate::error::Result;
use crate::grid::{Grid1D, Grid1DGpu};
use crate::numerics::fft_z2z_into;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MomentumQuantities {
    pub(super) norm_sqr: f64,
    pub(super) momentum_integral: f64,
    pub(super) momentum_sqr_integral: f64,
}

pub(super) fn momentum_quantities(
    psi: &CudaSlice<double2>,
    fft_workspace: &mut CudaSlice<double2>,
    grid: &Grid1D,
    grid_gpu: &Grid1DGpu,
    state: &mut StateGpu,
) -> Result<MomentumQuantities> {
    let momentum_quantities = &state
        .kernels
        .observables
        .as_ref()
        .unwrap()
        .momentum_quantities;
    let reduce_sums = &state.kernels.general.reduce_sums;
    let grid_size = grid.grid_size as u32;
    let stream = &state.stream;
    let workspace = &mut state.reduction_workspace;
    let config = workspace.launch_config;
    fft_z2z_into(
        psi,
        fft_workspace,
        stream,
        &grid_gpu.fft,
        FftDirection::Forward,
    )?;
    let weight = grid.x.spacing * grid.grid_size_inv;
    unsafe {
        let mut partials = workspace.partials_mut(3);
        stream
            .launch_builder(momentum_quantities)
            .arg(&*fft_workspace)
            .arg(&grid_gpu.x.mom)
            .arg(&mut partials)
            .arg(&grid_size)
            .launch(config)?;
    }

    let quantities = workspace.reduce::<3>(reduce_sums, weight, stream)?;
    let [norm_sqr, momentum_integral, momentum_sqr_integral] = quantities;
    Ok(MomentumQuantities {
        norm_sqr,
        momentum_integral,
        momentum_sqr_integral,
    })
}
