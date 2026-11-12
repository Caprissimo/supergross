use ndarray::Ix3;

use super::{StateGpu, SystemGpu};
use crate::closure::Closure;
use crate::components::{OneComponent, OneComponentGpu};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::grid::{Grid3D, Grid3DGpu};
use crate::kernels::Kernels3D1C;
use crate::numerics::normalize_component_gpu;
use crate::observables::{
    MOMENTUM_QUANTITIES_COUNT_3D1C, POSITION_QUANTITIES_COUNT_3D1C,
};
use crate::system::{Interaction1C, System3D1C, Trap3D};

impl SystemGpu<System3D1C> {
    pub(crate) fn new(
        grid: &Grid3D,
        comps: &OneComponent<Ix3, Trap3D, Interaction1C>,
    ) -> Result<Self> {
        let grid_size = grid.grid_size as u32;
        let state = StateGpu::new(
            grid_size,
            POSITION_QUANTITIES_COUNT_3D1C.max(MOMENTUM_QUANTITIES_COUNT_3D1C),
        )?;
        let v_ext = "__device__ double v_ext(double x, double y, double z, double t) { return 0.0; }".into();
        let v_int =
            "__device__ double v_int(double density, double t) { return 0.0; }"
                .into();
        let e_int =
            "__device__ double e_int(double density, double t) { return 0.0; }"
                .into();
        let kernels = Kernels3D1C::new(&state.context)?;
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
            kernels,
        })
    }

    pub(crate) fn set_trap<F>(&mut self, trap: &Closure<F>) {
        let arguments = trap.arguments();
        let body = trap.cuda_body();
        self.comps.c1.v_ext = format!(
            "__device__ double v_ext(double {}, double {}, double {}, double {}) {{ {} }}",
            arguments[0], arguments[1], arguments[2], arguments[3], body,
        );
        self.kernels.invalidate_kernels();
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
        self.kernels.invalidate_kernels();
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
        self.kernels.invalidate_position_quantities();
    }
}

impl Condensate<System3D1C> {
    pub(crate) fn normalize_gpu(&mut self) -> Result<()> {
        normalize_component_gpu(
            &mut self.gpu.comps.c1.psi,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
        )?;

        Ok(())
    }
}
