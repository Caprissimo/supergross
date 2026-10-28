use std::sync::Arc;

use ndarray::Ix2;

use super::{StateGpu, SystemGpu, SystemSpecGpu};
use crate::closure::Closure;
use crate::components::{OneComponent, OneComponentGpu};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::grid::{Grid2D, Grid2DGpu};
use crate::system::{Interaction1C, System2D1C, Trap2D};

impl SystemSpecGpu for System2D1C {
    const DIMENSION_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/two_dimensions.cu"
    ));
    const OPERATOR_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/operators/sys_2d1c.cu"
    ));
    const SPLIT_STEP_FOURIER_2_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/ground_state/sys_2d1c.cu"
    ));
    const OBSERVABLES_SOURCE: &'static str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/kernels/observables/sys_2d1c.cu"
    ));
    const POSITION_QUANTITIES_COUNT: usize = 8;
    const MOMENTUM_QUANTITIES_COUNT: usize = 5;
}

impl SystemGpu<System2D1C> {
    pub(crate) fn new(
        grid: &Grid2D,
        comps: &OneComponent<Ix2, Trap2D, Interaction1C>,
    ) -> Result<Self> {
        let grid_size = grid.grid_size as u32;
        let state = StateGpu::new::<System2D1C>(grid_size)?;
        let v_ext = "__device__ double v_ext(double x, double y, double t) { return 0.0; }".into();
        let v_int =
            "__device__ double v_int(double density, double t) { return 0.0; }"
                .into();
        let e_int =
            "__device__ double e_int(double density, double t) { return 0.0; }"
                .into();
        Ok(Self {
            grid: Grid2DGpu::new(grid, &state.stream)?,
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
}

impl Condensate<System2D1C> {
    pub fn set_trap<F>(&mut self, trap: Closure<F>)
    where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = trap.into_parts();
        self.comps.c1.v_ext = Arc::new(cpu);
        self.gpu.comps.c1.v_ext = format!(
            "__device__ double v_ext(double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], body,
        );
        self.gpu.state.kernels.invalidate_kernels();
    }

    pub fn set_interaction_potential<F>(
        &mut self,
        interaction_potential: Closure<F>,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = interaction_potential.into_parts();
        self.comps.c1.v_int = Arc::new(cpu);
        self.gpu.comps.c1.v_int = format!(
            "__device__ double v_int(double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], body,
        );
        self.gpu.state.kernels.invalidate_kernels();
    }

    pub fn set_interaction_energy_density<F>(
        &mut self,
        interaction_energy_density: Closure<F>,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        let (cpu, arguments, body) = interaction_energy_density.into_parts();
        self.comps.e_int = Arc::new(cpu);
        self.gpu.comps.e_int = format!(
            "__device__ double e_int(double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], body,
        );
        self.gpu.state.kernels.observables = None;
    }
}
