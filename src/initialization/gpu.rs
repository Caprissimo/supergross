mod helpers;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

use super::InitializationBackend;
use crate::components::ComponentsGpu;
use crate::condensate::Condensate;
use crate::condensate::gpu::SyncState;
use crate::error::Result;
use crate::system::System;

impl<S: System> Condensate<S>
where
    S::ComponentsGpu: ComponentsGpu<S::Components>,
{
    pub(super) fn use_gpu_for_initialization(
        &mut self,
        preserve_other_components: bool,
    ) -> Result<bool> {
        let use_gpu = match self.initialization_backend {
            InitializationBackend::Cpu => false,
            InitializationBackend::Gpu => true,
            InitializationBackend::Auto => {
                self.gpu.state.sync != SyncState::CpuNewer
            }
        };
        if use_gpu {
            if preserve_other_components {
                self.sync_gpu()?;
            }
            self.gpu.state.dirty_gpu();
        } else {
            if preserve_other_components {
                self.sync_cpu()?;
            }
            self.gpu.state.dirty_cpu();
        }
        self.gpu.state.clear_normalization_error_gpu()?;

        Ok(use_gpu)
    }
}
