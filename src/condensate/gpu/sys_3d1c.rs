use ndarray::Ix3;

use super::{StateGpu, SystemGpu, SystemSpecGpu};
use crate::closure::Closure;
use crate::components::{OneComponent, OneComponentGpu};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::numerics::normalize_component_gpu;
use crate::system::{Interaction1C, System3D1C, Trap3D};

impl SystemSpecGpu for System3D1C {
    const DIMENSION_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/three_dimensions.cu"
    ));
    const COMPONENT_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/one_component.cu"
    ));
    const OPERATOR_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/sys_3d1c.cu"
    ));
    const SPLIT_STEP_FOURIER_2_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/ground_state/sys_3d1c.cu"
    ));
    const OBSERVABLES_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/observables/sys_3d1c.cu"
    ));
    const POSITION_QUANTITIES_COUNT: usize = 10;
    const MOMENTUM_QUANTITIES_COUNT: usize = 7;
}

impl SystemGpu<System3D1C> {
    pub(crate) fn new(
        grid: &Grid3D,
        comps: &OneComponent<Ix3, Trap3D, Interaction1C>,
    ) -> Result<Self> {
        let grid_size = grid.grid_size as u32;
        let state = StateGpu::new::<System3D1C>(grid_size)?;
        let v_ext = "__device__ double v_ext(double x, double y, double z, double t) { return 0.0; }".into();
        let v_int =
            "__device__ double v_int(double density, double t) { return 0.0; }"
                .into();
        let e_int =
            "__device__ double e_int(double density, double t) { return 0.0; }"
                .into();
        Ok(Self {
            grid: Grid3DGpu::new(grid, &state.stream)?,
            comps: OneComponentGpu::new(
                comps,
                v_ext,
                v_int,
                e_int,
                &state.stream,
            )?,
            state,
        })
    }

    pub(crate) fn set_trap<F>(&mut self, trap: &Closure<F>) {
        let arguments = trap.arguments();
        let body = trap.cuda_body();
        self.comps.c1.v_ext = format!(
            "__device__ double v_ext(double {}, double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], arguments[3], body,
        );
        self.state.kernels.invalidate_kernels();
    }

    pub(crate) fn set_interaction_potential<F>(
        &mut self,
        interaction_potential: &Closure<F>,
    ) {
        let arguments = interaction_potential.arguments();
        let body = interaction_potential.cuda_body();
        self.comps.c1.v_int = format!(
            "__device__ double v_int(double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], body,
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
            "__device__ double e_int(double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], body,
        );
        self.state.kernels.observables = None;
    }
}

impl Condensate<System3D1C> {
    pub(crate) fn normalize_gpu(&mut self) -> Result<()> {
        normalize_component_gpu(
            &mut self.gpu.comps.c1.psi,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
        )?;

        Ok(())
    }
}
