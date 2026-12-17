use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};

use super::compile;
use super::general::PLANE_SOURCE;
use crate::error::Result;

const ROTATION_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/two_dimensions.cu"
));
pub(super) const ANGULAR_MOMENTUM_2D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/angular_momentum/two_dimensions.cu"
));

pub(crate) struct RotationKernels2D {
    pub(crate) build_rotating_operator: CudaFunction,
    pub(crate) build_rotating_operator_complex: CudaFunction,
    pub(crate) apply_rotating_step: CudaFunction,
    pub(crate) apply_rotating_step_complex: CudaFunction,
    pub(crate) apply_rotating_operator_x: CudaFunction,
    pub(crate) add_rotating_operator_y: CudaFunction,
}

impl RotationKernels2D {
    pub(crate) fn compile(
        context: &Arc<CudaContext>,
        step_source: &str,
    ) -> Result<Self> {
        let module = compile(
            format!("{ROTATION_SOURCE}\n{PLANE_SOURCE}\n{step_source}"),
            context,
        )?;

        Ok(Self {
            build_rotating_operator: module
                .load_function("build_rotating_operator")?,
            build_rotating_operator_complex: module
                .load_function("build_rotating_operator_complex")?,
            apply_rotating_step: module.load_function("apply_rotating_step")?,
            apply_rotating_step_complex: module
                .load_function("apply_rotating_step_complex")?,
            apply_rotating_operator_x: module
                .load_function("apply_rotating_operator_x")?,
            add_rotating_operator_y: module
                .load_function("add_rotating_operator_y")?,
        })
    }
}
