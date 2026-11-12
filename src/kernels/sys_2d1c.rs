use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};

use super::general::{GENERAL_SOURCE, OPERATOR_1C_SOURCE, OPERATOR_2D_SOURCE};
use super::{GeneralKernels, GroundStateSsf2Kernels, OperatorKernels, compile};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

const OPERATOR_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/sys_2d1c.cu"
));
const SPLIT_STEP_FOURIER_2_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/ground_state/sys_2d1c.cu"
));
const POSITION_QUANTITIES_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/position/sys_2d1c.cu"
));
const MOMENTUM_QUANTITIES_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/momentum/sys_2d1c.cu"
));
const ANGULAR_MOMENTUM_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/angular_momentum/sys_2d1c.cu"
));
const ROTATION_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/sys_2d1c.cu"
));

pub struct Kernels2D1C {
    pub(crate) general: GeneralKernels,
    pub(crate) operators: OperatorKernels,
    pub(crate) ground_state_ssf2: Option<GroundStateSsf2Kernels>,
    pub(crate) position_quantities: Option<CudaFunction>,
    pub(crate) momentum_quantities: CudaFunction,
    pub(crate) angular_momentum: CudaFunction,
    pub(crate) rotation: Option<RotationKernels2D1C>,
}

impl Kernels2D1C {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let momentum_module = compile(
            format!("{GENERAL_SOURCE}\n{MOMENTUM_QUANTITIES_SOURCE}"),
            context,
        )?;
        let angular_module = compile(
            format!("{GENERAL_SOURCE}\n{ANGULAR_MOMENTUM_SOURCE}"),
            context,
        )?;
        Ok(Self {
            general: GeneralKernels::new(context)?,
            operators: OperatorKernels::new(
                context,
                OPERATOR_2D_SOURCE,
                OPERATOR_1C_SOURCE,
            )?,
            ground_state_ssf2: None,
            position_quantities: None,
            momentum_quantities: momentum_module
                .load_function("momentum_quantities")?,
            angular_momentum: angular_module
                .load_function("angular_momentum")?,
            rotation: None,
        })
    }

    pub(crate) fn invalidate_kernels(&mut self) {
        self.invalidate_potential_kernels();
        self.invalidate_position_quantities();
    }

    pub(crate) fn invalidate_potential_kernels(&mut self) {
        self.operators.invalidate();
        self.ground_state_ssf2 = None;
    }

    pub(crate) fn invalidate_position_quantities(&mut self) {
        self.position_quantities = None;
    }
}

impl Condensate<System2D1C> {
    pub(crate) fn ensure_gp_potential_kernels(&mut self) -> Result<()> {
        self.gpu.kernels.operators.ensure_gp_potential(
            &self.gpu.state.context,
            self.dipolar_interaction.is_some(),
            || self.gpu.comps.kernel_source(OPERATOR_SOURCE),
        )
    }

    pub(crate) fn ensure_ground_state_ssf2_kernels(&mut self) -> Result<()> {
        if self.gpu.kernels.ground_state_ssf2.is_none() {
            self.gpu.kernels.ground_state_ssf2 =
                Some(GroundStateSsf2Kernels::compile(
                    &self.gpu.state.context,
                    self.gpu.comps.kernel_source(SPLIT_STEP_FOURIER_2_SOURCE),
                    self.dipolar_interaction.is_some(),
                )?);
        }

        Ok(())
    }

    pub(crate) fn ensure_position_quantities_kernel(&mut self) -> Result<()> {
        if self.gpu.kernels.position_quantities.is_none() {
            let source =
                self.gpu.comps.kernel_source(POSITION_QUANTITIES_SOURCE);
            let module = compile(
                format!("{GENERAL_SOURCE}\n{source}"),
                &self.gpu.state.context,
            )?;
            self.gpu.kernels.position_quantities =
                Some(module.load_function("position_quantities")?);
        }

        Ok(())
    }
}

pub(crate) struct RotationKernels2D1C {
    pub(crate) apply_rotating_step_x: CudaFunction,
    pub(crate) apply_rotating_step_y: CudaFunction,
    pub(crate) apply_rotating_operator_x: CudaFunction,
    pub(crate) add_rotating_operator_y: CudaFunction,
}

impl RotationKernels2D1C {
    pub(crate) fn compile(context: &Arc<CudaContext>) -> Result<Self> {
        let module = compile(ROTATION_SOURCE, context)?;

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

impl Kernels2D1C {
    pub(crate) fn ensure_rotation(
        &mut self,
        context: &Arc<CudaContext>,
    ) -> Result<()> {
        if self.rotation.is_none() {
            self.rotation = Some(RotationKernels2D1C::compile(context)?);
        }

        Ok(())
    }
}
