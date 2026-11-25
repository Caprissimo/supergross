use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};

use super::compile;
use crate::error::Result;

pub(super) const ANGULAR_MOMENTUM_2D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/angular_momentum/two_dimensions.cu"
));
const ROTATION_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/two_dimensions.cu"
));

pub(crate) struct RotationKernels2D {
    pub(crate) apply_rotating_step_x: CudaFunction,
    pub(crate) apply_rotating_step_y: CudaFunction,
    pub(crate) apply_rotating_operator_x: CudaFunction,
    pub(crate) add_rotating_operator_y: CudaFunction,
}

impl RotationKernels2D {
    pub(crate) fn compile(
        context: &Arc<CudaContext>,
        step_source: &str,
    ) -> Result<Self> {
        let module =
            compile(format!("{ROTATION_SOURCE}\n{step_source}"), context)?;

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
