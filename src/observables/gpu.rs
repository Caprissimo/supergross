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
use crate::condensate::gpu::{SyncState, SystemSpecGpu};
use crate::error::Result;

pub(crate) use helpers::{ReductionWorkspace, ResidualQuantities};

use super::ObservablesBackend;

impl<S: SystemSpecGpu> Condensate<S>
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
            self.ensure_observables_kernels()?;
        } else {
            self.sync_cpu()?;
        }

        Ok(use_gpu)
    }
}
