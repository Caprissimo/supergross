use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::compile_ptx;

use crate::closure::Closure;
use crate::error::Result;

pub(super) const GENERAL_SOURCE: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/general.cu"));
pub(super) const PLANE_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/frame/plane.cu"
));
pub(super) const OPERATOR_1D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/one_dimension.cu"
));
pub(super) const OPERATOR_2D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/two_dimensions.cu"
));
pub(super) const OPERATOR_3D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/three_dimensions.cu"
));
pub(super) const OPERATOR_1C_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/one_component.cu"
));
pub(super) const OPERATOR_2C_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/operators/two_components.cu"
));
const INITIALIZATION_1D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/initialization/one_dimension.cu"
));
const INITIALIZATION_2D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/initialization/two_dimensions.cu"
));
const INITIALIZATION_3D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/initialization/three_dimensions.cu"
));
const GAUSSIAN_MODES_1D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/initialization/gaussian_modes_1d.cu"
));
const GAUSSIAN_MODES_2D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/initialization/gaussian_modes_2d.cu"
));
const GAUSSIAN_MODES_3D_SOURCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/initialization/gaussian_modes_3d.cu"
));

pub(crate) struct GeneralKernels {
    pub(crate) reduce_sums: CudaFunction,
    pub(crate) norm_sqr_partials: CudaFunction,
    pub(crate) normalize_component: CudaFunction,
    pub(crate) build_kinetic_operator: CudaFunction,
    pub(crate) build_kinetic_operator_complex: CudaFunction,
    pub(crate) h_psi_norm_sqr_and_overlap_partials: CudaFunction,
    pub(crate) subtract_chemical_potential: CudaFunction,
    pub(crate) relative_residual: CudaFunction,
}

impl GeneralKernels {
    pub(crate) fn new(context: &Arc<CudaContext>) -> Result<Self> {
        let module = compile(GENERAL_SOURCE, context)?;

        Ok(Self {
            reduce_sums: module.load_function("reduce_sums")?,
            norm_sqr_partials: module.load_function("norm_sqr_partials")?,
            normalize_component: module.load_function("normalize_component")?,
            build_kinetic_operator: module
                .load_function("build_kinetic_operator")?,
            build_kinetic_operator_complex: module
                .load_function("build_kinetic_operator_complex")?,
            h_psi_norm_sqr_and_overlap_partials: module
                .load_function("h_psi_norm_sqr_and_overlap_partials")?,
            subtract_chemical_potential: module
                .load_function("subtract_chemical_potential")?,
            relative_residual: module.load_function("relative_residual")?,
        })
    }
}

pub(crate) struct OperatorKernels {
    pub(crate) apply_kinetic_operator: CudaFunction,
    pub(crate) apply_real_operator: CudaFunction,
    pub(crate) gp_potential: Option<CudaFunction>,
}

impl OperatorKernels {
    pub(crate) fn new(
        context: &Arc<CudaContext>,
        dimension_source: &str,
        component_source: &str,
    ) -> Result<Self> {
        let module = compile(
            format!("{dimension_source}\n{component_source}"),
            context,
        )?;
        Ok(Self {
            apply_kinetic_operator: module
                .load_function("apply_kinetic_operator")?,
            apply_real_operator: module.load_function("apply_real_operator")?,
            gp_potential: None,
        })
    }

    pub(crate) fn ensure_gp_potential(
        &mut self,
        context: &Arc<CudaContext>,
        dipolar: bool,
        source: impl FnOnce() -> String,
    ) -> Result<()> {
        if self.gp_potential.is_none() {
            let module = compile(source(), context)?;
            self.gp_potential = Some(module.load_function(if dipolar {
                "add_gp_potential_ddi"
            } else {
                "add_gp_potential"
            })?);
        }
        Ok(())
    }

    pub(crate) fn invalidate(&mut self) {
        self.gp_potential = None;
    }
}

pub(crate) struct GroundStateSsf2Kernels {
    pub(crate) build_and_apply_position_step: CudaFunction,
    pub(crate) apply_momentum_step: CudaFunction,
}

impl GroundStateSsf2Kernels {
    pub(crate) fn compile(
        context: &Arc<CudaContext>,
        source: String,
        dipolar: bool,
    ) -> Result<Self> {
        let module = compile(source, context)?;
        Ok(Self {
            build_and_apply_position_step: module.load_function(
                if dipolar {
                    "build_and_apply_position_step_ddi"
                } else {
                    "build_and_apply_position_step"
                },
            )?,
            apply_momentum_step: module.load_function("apply_momentum_step")?,
        })
    }
}

pub(crate) struct EvolveSsf2Kernels {
    pub(crate) apply_position_step: CudaFunction,
    pub(crate) apply_momentum_step: CudaFunction,
}

impl EvolveSsf2Kernels {
    pub(crate) fn compile(
        context: &Arc<CudaContext>,
        source: String,
        dipolar: bool,
    ) -> Result<Self> {
        let module = compile(source, context)?;
        Ok(Self {
            apply_position_step: module.load_function(if dipolar {
                "apply_position_step_ddi"
            } else {
                "apply_position_step"
            })?,
            apply_momentum_step: module.load_function("apply_momentum_step")?,
        })
    }
}

pub(crate) fn compile(
    source: impl AsRef<str>,
    context: &Arc<CudaContext>,
) -> Result<Arc<CudaModule>> {
    Ok(context.load_module(compile_ptx(source)?)?)
}

fn compile_initialization<F>(
    context: &Arc<CudaContext>,
    template: &str,
    init: &Closure<F>,
) -> Result<CudaFunction> {
    let arguments = init
        .arguments()
        .iter()
        .map(|name| format!("double {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    let source = template.replace(
        "__INITIALIZATION__",
        &format!(
            "__device__ auto init({arguments}) {{ {} }}",
            init.cuda_body(),
        ),
    );
    let module = compile(source, context)?;

    Ok(module.load_function("initialize_psi")?)
}

pub(crate) fn compile_initialization_1d<F>(
    context: &Arc<CudaContext>,
    init: &Closure<F>,
) -> Result<CudaFunction> {
    compile_initialization(context, INITIALIZATION_1D_SOURCE, init)
}

pub(crate) fn compile_initialization_2d<F>(
    context: &Arc<CudaContext>,
    init: &Closure<F>,
) -> Result<CudaFunction> {
    compile_initialization(context, INITIALIZATION_2D_SOURCE, init)
}

pub(crate) fn compile_initialization_3d<F>(
    context: &Arc<CudaContext>,
    init: &Closure<F>,
) -> Result<CudaFunction> {
    compile_initialization(context, INITIALIZATION_3D_SOURCE, init)
}

pub(crate) fn compile_gaussian_modes_1d(
    context: &Arc<CudaContext>,
) -> Result<CudaFunction> {
    let module = compile(GAUSSIAN_MODES_1D_SOURCE, context)?;
    Ok(module.load_function("initialize_psi_gaussian_modes")?)
}

pub(crate) fn compile_gaussian_modes_2d(
    context: &Arc<CudaContext>,
) -> Result<CudaFunction> {
    let module = compile(GAUSSIAN_MODES_2D_SOURCE, context)?;
    Ok(module.load_function("initialize_psi_gaussian_modes")?)
}

pub(crate) fn compile_gaussian_modes_3d(
    context: &Arc<CudaContext>,
) -> Result<CudaFunction> {
    let module = compile(GAUSSIAN_MODES_3D_SOURCE, context)?;
    Ok(module.load_function("initialize_psi_gaussian_modes")?)
}
