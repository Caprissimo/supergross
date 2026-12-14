use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};

use super::compile;
use crate::error::Result;

pub(super) const TRANSPOSE_YZ_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/numerics/transpose_yz.cu"
));
const ROTATION_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/three_dimensions.cu"
));
pub(super) const ANGULAR_MOMENTUM_3D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/angular_momentum/three_dimensions.cu"
));

pub(crate) struct RotationKernels3D {
    pub(crate) apply_rotating_step_x: CudaFunction,
    pub(crate) apply_rotating_step_y: CudaFunction,
    pub(crate) apply_rotating_step_z: CudaFunction,
    pub(crate) apply_rotating_operator_x: CudaFunction,
    pub(crate) add_rotating_operator_y: CudaFunction,
    pub(crate) add_rotating_operator_z: CudaFunction,
}

impl RotationKernels3D {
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
            apply_rotating_step_z: module
                .load_function("apply_rotating_step_z")?,
            apply_rotating_operator_x: module
                .load_function("apply_rotating_operator_x")?,
            add_rotating_operator_y: module
                .load_function("add_rotating_operator_y")?,
            add_rotating_operator_z: module
                .load_function("add_rotating_operator_z")?,
        })
    }
}
