mod kernels;
mod sys_1d1c;

use std::sync::Arc;

use cudarc::cublas::{CudaBlas, sys::cublasPointerMode_t};
use cudarc::driver::{CudaContext, CudaStream};

use crate::error::Result;

use self::kernels::KernelsGeneral;

pub(crate) use sys_1d1c::GpuSystem1D1C;

pub(crate) struct GpuExecution {
    pub(crate) context: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) blas: CudaBlas,
    pub(crate) kernels: KernelsGeneral,
}

impl GpuExecution {
    pub(crate) fn new() -> Result<Self> {
        let context = CudaContext::new(0)?;
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone())?;
        blas.set_pointer_mode(cublasPointerMode_t::CUBLAS_POINTER_MODE_DEVICE)?;
        let kernels = KernelsGeneral::new(&context)?;

        Ok(Self {
            context,
            stream,
            blas,
            kernels,
        })
    }
}
