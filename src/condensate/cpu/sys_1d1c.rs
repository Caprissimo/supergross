use std::sync::Arc;

use ndarray::Zip;
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid1D;
use crate::numerics::normalize_component_cpu;
use crate::system::{Interaction1C, System1D1C, Trap1D};
use crate::validation::{axis_point_count, positive_finite};
use crate::workspace::Workspace1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn normalize_cpu(&mut self) -> Result<()> {
        normalize_component_cpu(
            &mut self.comps.c1.psi,
            self.grid.x.spacing,
            self.comps.c1.normalization,
        )?;

        Ok(())
    }

    pub fn new(
        size_x_pow: u32,
        lx: f64,
        normalization: f64,
        mass: f64,
    ) -> Result<Self> {
        let size_x = axis_point_count("size_x_pow", size_x_pow)?;
        positive_finite("lx", lx)?;
        positive_finite("normalization", normalization)?;
        positive_finite("mass", mass)?;
        let grid = Grid1D::new(size_x, lx);

        let v_ext: Trap1D = Arc::new(|_, _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);
        let e_int: Interaction1C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let mut psi = Zip::from(&grid.x.pos).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });
        normalize_component_cpu(&mut psi, grid.x.spacing, normalization)?;

        let comps = OneComponent::new(
            psi,
            normalization,
            #[cfg(feature = "cuda")]
            grid.x.spacing,
            mass,
            v_ext,
            v_int,
            e_int,
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System1D1C>::new(&grid, &comps)?;

        let workspace = Workspace1D1C::new(
            size_x,
            #[cfg(feature = "cuda")]
            &gpu.state.stream,
        )?;

        Ok(Self {
            grid,
            comps,
            workspace,
            frame: None,
            dipolar_interaction: None,
            ground_state_constraint: None,
            imaginary_time: 0.0,
            real_time: 0.0,
            ground_state_method: None,
            evolve_method: None,
            ground_state_monitor: None,
            evolve_monitor: None,
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "cuda")]
            initialization_backend: Default::default(),
            #[cfg(feature = "cuda")]
            observables_backend: Default::default(),
        })
    }
}
