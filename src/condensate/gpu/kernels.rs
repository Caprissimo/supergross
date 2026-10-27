use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::compile_ptx;

use crate::error::Result;

pub(crate) struct Kernels {
    pub(crate) normalize_component_with: CudaFunction,
    pub(crate) build_kinetic_operator: CudaFunction,
    pub(crate) subtract_chemical_potential: CudaFunction,
    pub(crate) relative_residual: CudaFunction,
    pub(crate) apply_kinetic_operator: CudaFunction,
    pub(crate) gpe_potential: Option<CudaFunction>,
}

impl Kernels {
    pub(crate) fn new(
        context: &Arc<CudaContext>,
        dimension_source: &str,
    ) -> Result<Self> {
        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/general.cu"
        ));
        let ptx = compile_ptx(source)?;
        let module = context.load_module(ptx)?;

        let ptx = compile_ptx(dimension_source)?;
        let dimension_module = context.load_module(ptx)?;

        Ok(Self {
            normalize_component_with: module
                .load_function("normalize_component_with")?,
            build_kinetic_operator: module
                .load_function("build_kinetic_operator")?,
            subtract_chemical_potential: module
                .load_function("subtract_chemical_potential")?,
            relative_residual: module.load_function("relative_residual")?,
            apply_kinetic_operator: dimension_module
                .load_function("apply_kinetic_operator")?,
            gpe_potential: None,
        })
    }

    pub(crate) fn ensure_gpe_potential(
        &mut self,
        context: &Arc<CudaContext>,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.gpe_potential.is_none() {
            let ptx = compile_ptx(source())?;
            let module = context.load_module(ptx)?;
            self.gpe_potential =
                Some(module.load_function("add_gpe_potential")?);
        }
        Ok(())
    }
}
