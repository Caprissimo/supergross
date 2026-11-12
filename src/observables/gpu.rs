mod helpers;
mod one_dimension;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;
mod three_dimensions;
mod two_dimensions;

use crate::components::ComponentsGpu;
use crate::condensate::Condensate;
use crate::condensate::gpu::SyncState;
use crate::error::Result;
use crate::system::System;

pub(crate) use helpers::{ReductionWorkspace, ResidualQuantities};
pub(crate) use sys_1d1c::{
    MOMENTUM_QUANTITIES_COUNT as MOMENTUM_QUANTITIES_COUNT_1D1C,
    POSITION_QUANTITIES_COUNT as POSITION_QUANTITIES_COUNT_1D1C,
};
pub(crate) use sys_1d2c::{
    MOMENTUM_QUANTITIES_COUNT as MOMENTUM_QUANTITIES_COUNT_1D2C,
    POSITION_QUANTITIES_COUNT as POSITION_QUANTITIES_COUNT_1D2C,
};
pub(crate) use sys_2d1c::{
    MOMENTUM_QUANTITIES_COUNT as MOMENTUM_QUANTITIES_COUNT_2D1C,
    POSITION_QUANTITIES_COUNT as POSITION_QUANTITIES_COUNT_2D1C,
};
pub(crate) use sys_2d2c::{
    MOMENTUM_QUANTITIES_COUNT as MOMENTUM_QUANTITIES_COUNT_2D2C,
    POSITION_QUANTITIES_COUNT as POSITION_QUANTITIES_COUNT_2D2C,
};
pub(crate) use sys_3d1c::{
    MOMENTUM_QUANTITIES_COUNT as MOMENTUM_QUANTITIES_COUNT_3D1C,
    POSITION_QUANTITIES_COUNT as POSITION_QUANTITIES_COUNT_3D1C,
};
pub(crate) use sys_3d2c::{
    MOMENTUM_QUANTITIES_COUNT as MOMENTUM_QUANTITIES_COUNT_3D2C,
    POSITION_QUANTITIES_COUNT as POSITION_QUANTITIES_COUNT_3D2C,
};

use super::ObservablesBackend;

impl<S: System> Condensate<S>
where
    S::ComponentsGpu: ComponentsGpu<S::Components>,
{
    pub(super) fn use_gpu_for_observables(&mut self) -> Result<bool> {
        let use_gpu = match self.observables_backend {
            ObservablesBackend::Cpu => false,
            ObservablesBackend::Gpu => true,
            ObservablesBackend::Auto => {
                self.gpu.state.sync != SyncState::CpuNewer
            }
        };
        if use_gpu {
            self.sync_gpu()?;
        } else {
            self.sync_cpu()?;
        }

        Ok(use_gpu)
    }
}
