use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::compile_ptx;

use crate::error::Result;

pub(crate) struct GeneralKernels {
    pub(crate) reduce_sums: CudaFunction,
    pub(crate) normalize_component: CudaFunction,
    pub(crate) build_kinetic_operator: CudaFunction,
    pub(crate) subtract_chemical_potential: CudaFunction,
    pub(crate) relative_residual: CudaFunction,
}

impl GeneralKernels {
    fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/general.cu"
        ));
        let ptx = compile_ptx(source)?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            reduce_sums: module.load_function("reduce_sums")?,
            normalize_component: module.load_function("normalize_component")?,
            build_kinetic_operator: module
                .load_function("build_kinetic_operator")?,
            subtract_chemical_potential: module
                .load_function("subtract_chemical_potential")?,
            relative_residual: module.load_function("relative_residual")?,
        })
    }
}

pub(crate) struct GroundStateSsf2Kernels {
    pub(crate) build_and_apply_position_step: CudaFunction,
    pub(crate) apply_momentum_step: CudaFunction,
}

pub(crate) struct ObservablesKernels {
    pub(crate) position_quantities: CudaFunction,
    pub(crate) momentum_quantities: CudaFunction,
    pub(crate) angular_momentum: Option<CudaFunction>,
}

pub(crate) struct Kernels {
    pub(crate) general: GeneralKernels,
    pub(crate) apply_kinetic_operator: CudaFunction,
    pub(crate) apply_position_step: CudaFunction,
    pub(crate) gp_potential: Option<CudaFunction>,
    pub(crate) ground_state_ssf2: Option<GroundStateSsf2Kernels>,
    pub(crate) observables: Option<ObservablesKernels>,
}

impl Kernels {
    pub(crate) fn new(
        context: &Arc<CudaContext>,
        dimension_source: &str,
        component_source: &str,
    ) -> Result<Self> {
        let general = GeneralKernels::new(context)?;

        let ptx =
            compile_ptx(format!("{dimension_source}\n{component_source}"))?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            general,
            apply_kinetic_operator: module
                .load_function("apply_kinetic_operator")?,
            apply_position_step: module.load_function("apply_position_step")?,
            gp_potential: None,
            ground_state_ssf2: None,
            observables: None,
        })
    }

    pub(crate) fn ensure_gp_potential_kernels(
        &mut self,
        context: &Arc<CudaContext>,
        dipolar: bool,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.gp_potential.is_none() {
            let ptx = compile_ptx(source())?;
            let module = context.load_module(ptx)?;
            self.gp_potential = Some(module.load_function(if dipolar {
                "add_gp_potential_ddi"
            } else {
                "add_gp_potential"
            })?);
        }

        Ok(())
    }

    pub(crate) fn ensure_ground_state_ssf2_kernels(
        &mut self,
        context: &Arc<CudaContext>,
        dipolar: bool,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.ground_state_ssf2.is_none() {
            let ptx = compile_ptx(source())?;
            let module = context.load_module(ptx)?;
            self.ground_state_ssf2 = Some(GroundStateSsf2Kernels {
                build_and_apply_position_step: module.load_function(
                    if dipolar {
                        "build_and_apply_position_step_ddi"
                    } else {
                        "build_and_apply_position_step"
                    },
                )?,
                apply_momentum_step: module
                    .load_function("apply_momentum_step")?,
            });
        }

        Ok(())
    }

    pub(crate) fn ensure_observables_kernels(
        &mut self,
        context: &Arc<CudaContext>,
        angular_momentum: bool,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.observables.is_none() {
            let ptx = compile_ptx(source())?;
            let module = context.load_module(ptx)?;
            self.observables = Some(ObservablesKernels {
                position_quantities: module
                    .load_function("position_quantities")?,
                momentum_quantities: module
                    .load_function("momentum_quantities")?,
                angular_momentum: if angular_momentum {
                    Some(module.load_function("angular_momentum")?)
                } else {
                    None
                },
            });
        }

        Ok(())
    }

    pub(crate) fn invalidate_kernels(&mut self) {
        self.gp_potential = None;
        self.ground_state_ssf2 = None;
        self.observables = None;
    }
}
