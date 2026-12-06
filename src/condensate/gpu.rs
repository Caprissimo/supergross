mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

use std::sync::Arc;

use cudarc::cublas::{CudaBlas, sys::cublasPointerMode_t};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, LaunchConfig};

use crate::components::ComponentsGpu;
use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::observables::{ReductionWorkspace, ResidualQuantities};
use crate::system::System;

pub(crate) struct SystemGpu<S: System> {
    pub(crate) grid: S::GridGpu,
    pub(crate) comps: S::ComponentsGpu,
    pub(crate) state: StateGpu,
    pub(crate) kernels: S::Kernels,
}

impl<S: System> Condensate<S>
where
    S::ComponentsGpu: ComponentsGpu<S::Components>,
{
    pub(crate) fn sync_cpu(&mut self) -> Result<()> {
        if self.gpu.state.sync == SyncState::GpuNewer {
            self.gpu
                .comps
                .psi_dtoh(&mut self.comps, &self.gpu.state.stream)?;
            self.gpu.state.sync = SyncState::Synced;
        }

        Ok(())
    }

    pub(crate) fn sync_gpu(&mut self) -> Result<()> {
        if self.gpu.state.sync == SyncState::CpuNewer {
            self.gpu
                .comps
                .psi_htod(&self.comps, &self.gpu.state.stream)?;
            self.gpu.state.sync = SyncState::Synced;
        }

        Ok(())
    }
}

const DEFAULT_BLOCK_SIZE: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyncState {
    Synced,
    CpuNewer,
    GpuNewer,
}

pub(crate) struct StateGpu {
    pub(crate) context: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) blas: CudaBlas,
    pub(crate) residual_quantities: ResidualQuantities,
    pub(crate) reduction_workspace: ReductionWorkspace,
    pub(crate) unweighted_norm: CudaSlice<f64>,
    pub(crate) normalization_error: CudaSlice<u32>,
    pub(crate) launch_config: LaunchConfig,
    pub(crate) sync: SyncState,
}

impl StateGpu {
    pub(crate) fn check_normalization_error_gpu(&self) -> Result<()> {
        let mut error = [0_u32];
        self.stream
            .memcpy_dtoh(&self.normalization_error, &mut error)?;

        let reason = match error[0] {
            0 => return Ok(()),
            1 => "computed norm must be finite and positive",
            2 => "normalization factor must be finite and positive",
            _ => "unknown GPU normalization error",
        };

        Err(SuperGrossError::NormalizationFailed { reason })
    }

    pub(crate) fn clear_normalization_error_gpu(&mut self) -> Result<()> {
        self.stream.memset_zeros(&mut self.normalization_error)?;
        Ok(())
    }

    pub(crate) fn launch_config(grid_size: u32) -> LaunchConfig {
        let threads = DEFAULT_BLOCK_SIZE.min(grid_size);
        LaunchConfig {
            grid_dim: (grid_size / threads, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub(crate) fn dirty_cpu(&mut self) {
        self.sync = SyncState::CpuNewer;
    }

    pub(crate) fn dirty_gpu(&mut self) {
        self.sync = SyncState::GpuNewer;
    }

    pub(crate) fn new(grid_size: u32, quantities_count: usize) -> Result<Self> {
        let context = CudaContext::new(0)?;
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone())?;
        blas.set_pointer_mode(cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE)?;
        let launch_config = Self::launch_config(grid_size);
        let residual_quantities = ResidualQuantities::new(&stream)?;
        let reduction_workspace =
            ReductionWorkspace::new(grid_size, quantities_count, &stream)?;
        let unweighted_norm = stream.alloc_zeros(1)?;
        let normalization_error = stream.alloc_zeros(1)?;

        Ok(Self {
            context,
            stream,
            blas,
            residual_quantities,
            reduction_workspace,
            unweighted_norm,
            normalization_error,
            launch_config,
            sync: SyncState::Synced,
        })
    }
}
