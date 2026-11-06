use ndarray::Ix3;

use super::{StateGpu, SystemGpu, SystemSpecGpu};
use crate::closure::Closure;
use crate::components::{ComponentId, TwoComponents, TwoComponentsGpu};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::numerics::normalize_component_gpu;
use crate::system::{Interaction2C, System3D2C, Trap3D};

impl SystemSpecGpu for System3D2C {
    const DIMENSION_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/three_dimensions.cu"
    ));
    const COMPONENT_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/two_components.cu"
    ));
    const OPERATOR_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/sys_3d2c.cu"
    ));
    const SPLIT_STEP_FOURIER_2_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/ground_state/sys_3d2c.cu"
    ));
    const OBSERVABLES_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/observables/sys_3d2c.cu"
    ));
    const POSITION_QUANTITIES_COUNT: usize = 19;
    const MOMENTUM_QUANTITIES_COUNT: usize = 7;
}

impl SystemGpu<System3D2C> {
    pub(crate) fn new(
        grid: &Grid3D,
        comps: &TwoComponents<Ix3, Trap3D, Interaction2C>,
    ) -> Result<Self> {
        let grid_size = grid.grid_size as u32;
        let state = StateGpu::new::<System3D2C>(grid_size)?;
        let v_ext1 =
            "__device__ double v_ext1(double x, double y, double z, double t) { return 0.0; }"
                .into();
        let v_ext2 =
            "__device__ double v_ext2(double x, double y, double z, double t) { return 0.0; }"
                .into();
        let v_int1 =
            "__device__ double v_int1(double n1, double n2, double t) { return 0.0; }"
                .into();
        let v_int2 =
            "__device__ double v_int2(double n1, double n2, double t) { return 0.0; }"
                .into();
        let e_int =
            "__device__ double e_int(double n1, double n2, double t) { return 0.0; }"
                .into();
        Ok(Self {
            grid: Grid3DGpu::new(grid, &state.stream)?,
            comps: TwoComponentsGpu::new(
                comps,
                (v_ext1, v_ext2),
                (v_int1, v_int2),
                e_int,
                &state.stream,
            )?,
            state,
        })
    }

    pub(crate) fn set_trap<F>(
        &mut self,
        component: ComponentId,
        trap: &Closure<F>,
    ) {
        let arguments = trap.arguments();
        let body = trap.cuda_body();
        let (gpu_comp, name) = match component {
            ComponentId::First => (&mut self.comps.c1, "v_ext1"),
            ComponentId::Second => (&mut self.comps.c2, "v_ext2"),
        };
        gpu_comp.v_ext = format!(
            "__device__ double {name}(double {}, double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], arguments[3], body,
        );
        self.state.kernels.invalidate_kernels();
    }

    pub(crate) fn set_interaction_potential<F>(
        &mut self,
        component: ComponentId,
        interaction_potential: &Closure<F>,
    ) {
        let arguments = interaction_potential.arguments();
        let body = interaction_potential.cuda_body();
        let (gpu_comp, name) = match component {
            ComponentId::First => (&mut self.comps.c1, "v_int1"),
            ComponentId::Second => (&mut self.comps.c2, "v_int2"),
        };
        gpu_comp.v_int = format!(
            "__device__ double {name}(double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], body,
        );
        self.state.kernels.invalidate_kernels();
    }

    pub(crate) fn set_interaction_energy_density<F>(
        &mut self,
        interaction_energy_density: &Closure<F>,
    ) {
        let arguments = interaction_energy_density.arguments();
        let body = interaction_energy_density.cuda_body();
        self.comps.e_int = format!(
            "__device__ double e_int(double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], body,
        );
        self.state.kernels.observables = None;
    }
}

impl Condensate<System3D2C> {
    pub(crate) fn normalize_gpu(&mut self) -> Result<()> {
        normalize_component_gpu(
            &mut self.gpu.comps.c1.psi,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
        )?;
        normalize_component_gpu(
            &mut self.gpu.comps.c2.psi,
            self.comps.c2.target_unweighted_norm,
            &mut self.gpu.state,
        )?;

        Ok(())
    }
}
