use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::compile_ptx;

use crate::error::Result;

pub(crate) struct FrameKernels2D1C {
    pub(crate) apply_rotating_step_x: CudaFunction,
    pub(crate) apply_rotating_step_y: CudaFunction,
    pub(crate) apply_rotating_operator_x: CudaFunction,
    pub(crate) add_rotating_operator_y: CudaFunction,
}

impl FrameKernels2D1C {
    pub(crate) fn compile(context: &Arc<CudaContext>) -> Result<Self> {
        let ptx = compile_ptx(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/frame/sys_2d1c.cu"
        )))?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            apply_rotating_step_x: module
                .load_function("apply_rotating_step_x")?,
            apply_rotating_step_y: module
                .load_function("apply_rotating_step_y")?,
            apply_rotating_operator_x: module
                .load_function("apply_rotating_operator_x")?,
            add_rotating_operator_y: module
                .load_function("add_rotating_operator_y")?,
        })
    }
}
