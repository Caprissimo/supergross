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

pub(crate) struct SplitStepFourier2Kernels {
    pub(crate) apply_position_step: CudaFunction,
    pub(crate) apply_momentum_step: CudaFunction,
}

pub(crate) struct ObservablesKernels {
    pub(crate) position_quantities: CudaFunction,
    pub(crate) momentum_quantities: CudaFunction,
}

pub(crate) struct Kernels {
    pub(crate) general: GeneralKernels,
    pub(crate) apply_kinetic_operator: CudaFunction,
    pub(crate) gp_potential: Option<CudaFunction>,
    pub(crate) split_step_fourier_2: Option<SplitStepFourier2Kernels>,
    pub(crate) observables: Option<ObservablesKernels>,
}

impl Kernels {
    pub(crate) fn new(
        context: &Arc<CudaContext>,
        dimension_source: &str,
    ) -> Result<Self> {
        let general = GeneralKernels::new(context)?;

        let ptx = compile_ptx(dimension_source)?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            general,
            apply_kinetic_operator: module
                .load_function("apply_kinetic_operator")?,
            gp_potential: None,
            split_step_fourier_2: None,
            observables: None,
        })
    }

    pub(crate) fn ensure_gp_potential(
        &mut self,
        context: &Arc<CudaContext>,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.gp_potential.is_none() {
            let ptx = compile_ptx(source())?;
            let module = context.load_module(ptx)?;
            self.gp_potential = Some(module.load_function("add_gp_potential")?);
        }

        Ok(())
    }

    pub(crate) fn ensure_split_step_fourier_2(
        &mut self,
        context: &Arc<CudaContext>,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.split_step_fourier_2.is_none() {
            let ptx = compile_ptx(source())?;
            let module = context.load_module(ptx)?;
            self.split_step_fourier_2 = Some(SplitStepFourier2Kernels {
                apply_position_step: module
                    .load_function("apply_position_step")?,
                apply_momentum_step: module
                    .load_function("apply_momentum_step")?,
            });
        }

        Ok(())
    }

    pub(crate) fn ensure_observables(
        &mut self,
        context: &Arc<CudaContext>,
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
            });
        }

        Ok(())
    }

    pub(crate) fn invalidate_kernels(&mut self) {
        self.gp_potential = None;
        self.split_step_fourier_2 = None;
        self.observables = None;
    }
}
