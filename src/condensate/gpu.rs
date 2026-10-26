mod kernels;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_3d1c;

use std::sync::Arc;

use cudarc::cublas::{CudaBlas, sys::cublasPointerMode_t};
use cudarc::driver::{CudaContext, CudaStream, LaunchConfig};

use crate::error::Result;
use crate::numerics::ResidualQuantities;

use self::kernels::KernelsGeneral;

pub(crate) use sys_1d1c::GpuSystem1D1C;
pub(crate) use sys_1d2c::GpuSystem1D2C;
pub(crate) use sys_2d1c::GpuSystem2D1C;
pub(crate) use sys_3d1c::GpuSystem3D1C;

const DEFAULT_BLOCK_SIZE: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyncState {
    Synced,
    CpuNewer,
    GpuNewer,
}

pub(crate) struct GpuState {
    pub(crate) context: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) blas: CudaBlas,
    pub(crate) kernels: KernelsGeneral,
    pub(crate) residual_quantities: ResidualQuantities,
    pub(crate) launch_config: LaunchConfig,
    pub(crate) sync: SyncState,
}

impl GpuState {
    pub(crate) fn launch_config(n: u32) -> LaunchConfig {
        let threads = DEFAULT_BLOCK_SIZE.min(n);
        LaunchConfig {
            grid_dim: (n / threads, 1, 1),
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

    pub(crate) fn new(n: u32) -> Result<Self> {
        let context = CudaContext::new(0)?;
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone())?;
        blas.set_pointer_mode(cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE)?;
        let kernels = KernelsGeneral::new(&context)?;
        let launch_config = Self::launch_config(n);
        let residual_quantities = ResidualQuantities::new(&stream)?;

        Ok(Self {
            context,
            stream,
            blas,
            kernels,
            residual_quantities,
            launch_config,
            sync: SyncState::Synced,
        })
    }
}
