use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction};
use cudarc::nvrtc::compile_ptx;

use crate::error::Result;

pub(crate) struct KernelsGeneral {
    pub(crate) normalize_component_with: CudaFunction,
    pub(crate) build_kinetic_operator: CudaFunction,
    pub(crate) subtract_chemical_potential: CudaFunction,
    pub(crate) relative_residual: CudaFunction,
}

impl KernelsGeneral {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/kernels/general.cu"
        ));
        let ptx = compile_ptx(source)?;
        let module = context.load_module(ptx)?;

        Ok(Self {
            normalize_component_with: module
                .load_function("normalize_component_with")?,
            build_kinetic_operator: module
                .load_function("build_kinetic_operator")?,
            subtract_chemical_potential: module
                .load_function("subtract_chemical_potential")?,
            relative_residual: module.load_function("relative_residual")?,
        })
    }
}
