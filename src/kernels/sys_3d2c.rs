use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};

use super::general::{GENERAL_SOURCE, OPERATOR_2C_SOURCE, OPERATOR_3D_SOURCE};
use super::three_dimensions::{
    ANGULAR_MOMENTUM_3D_SOURCE, RotationKernels3D, TRANSPOSE_YZ_SOURCE,
};
use super::{
    EvolveSsf2Kernels, GeneralKernels, GroundStateSsf2Kernels, OperatorKernels,
    compile,
};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::TRANSPOSE_TILE_SIZE;
use crate::system::System3D2C;

const OPERATOR_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/sys_3d2c.cu"
));
const SPLIT_STEP_FOURIER_2_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/ground_state/sys_3d2c.cu"
));
const SPLIT_STEP_FOURIER_2_COMPLEX_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/evolve/sys_3d2c.cu"
));
const ROTATING_STEP_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/ground_state/sys_3d2c.cu"
));
const ROTATING_STEP_COMPLEX_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/evolve/sys_3d2c.cu"
));
const POSITION_QUANTITIES_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/position/sys_3d2c.cu"
));
const MOMENTUM_QUANTITIES_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/observables/momentum/sys_3d2c.cu"
));

pub struct Kernels3D2C {
    pub(crate) general: GeneralKernels,
    pub(crate) operators: OperatorKernels,
    pub(crate) ground_state_ssf2: Option<GroundStateSsf2Kernels>,
    pub(crate) evolve_ssf2: Option<EvolveSsf2Kernels>,
    pub(crate) position_quantities: Option<CudaFunction>,
    pub(crate) momentum_quantities: CudaFunction,
    pub(crate) angular_momentum_axes: CudaFunction,
    pub(crate) transpose_yz: CudaFunction,
    pub(crate) rotation: Option<RotationKernels3D>,
    pub(crate) rotation_complex: Option<RotationKernels3D>,
}

impl Kernels3D2C {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let momentum_module = compile(
            format!(
                "{GENERAL_SOURCE}\n{MOMENTUM_QUANTITIES_SOURCE}\n{ANGULAR_MOMENTUM_3D_SOURCE}\n#define TILE_SIZE {TRANSPOSE_TILE_SIZE}\n{TRANSPOSE_YZ_SOURCE}"
            ),
            context,
        )?;
        Ok(Self {
            general: GeneralKernels::new(context)?,
            operators: OperatorKernels::new(
                context,
                OPERATOR_3D_SOURCE,
                OPERATOR_2C_SOURCE,
            )?,
            ground_state_ssf2: None,
            evolve_ssf2: None,
            position_quantities: None,
            momentum_quantities: momentum_module
                .load_function("momentum_quantities")?,
            angular_momentum_axes: momentum_module
                .load_function("angular_momentum_axes")?,
            transpose_yz: momentum_module.load_function("transpose_yz")?,
            rotation: None,
            rotation_complex: None,
        })
    }

    pub(crate) fn invalidate_kernels(&mut self) {
        self.invalidate_potential_kernels();
        self.invalidate_position_quantities();
    }

    pub(crate) fn invalidate_potential_kernels(&mut self) {
        self.operators.invalidate();
        self.ground_state_ssf2 = None;
        self.evolve_ssf2 = None;
    }

    pub(crate) fn invalidate_position_quantities(&mut self) {
        self.position_quantities = None;
    }
}

impl Condensate<System3D2C> {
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

    pub(crate) fn ensure_evolve_ssf2_kernels(&mut self) -> Result<()> {
        if self.gpu.kernels.evolve_ssf2.is_none() {
            self.gpu.kernels.evolve_ssf2 = Some(EvolveSsf2Kernels::compile(
                &self.gpu.state.context,
                self.gpu
                    .comps
                    .kernel_source(SPLIT_STEP_FOURIER_2_COMPLEX_SOURCE),
                self.dipolar_interaction.is_some(),
            )?);
        }

        Ok(())
    }

    pub(crate) fn ensure_rotation_kernels(&mut self) -> Result<()> {
        if self.gpu.kernels.rotation.is_none() {
            self.gpu.kernels.rotation = Some(RotationKernels3D::compile(
                &self.gpu.state.context,
                ROTATING_STEP_SOURCE,
            )?);
        }

        Ok(())
    }

    pub(crate) fn ensure_rotation_complex_kernels(&mut self) -> Result<()> {
        if self.gpu.kernels.rotation_complex.is_none() {
            self.gpu.kernels.rotation_complex =
                Some(RotationKernels3D::compile(
                    &self.gpu.state.context,
                    ROTATING_STEP_COMPLEX_SOURCE,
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
