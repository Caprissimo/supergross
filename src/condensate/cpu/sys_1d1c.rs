use std::sync::Arc;

use ndarray::{Array1, ArrayView1, Zip};
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid1D;
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System1D1C, Trap1D};
use crate::validation::{axis_point_count, positive_finite};

impl Condensate<System1D1C> {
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
        normalize_component(&mut psi, grid.x.spacing, normalization)?;

        let comps = OneComponent::new(
            psi,
            normalization,
            #[cfg(feature = "cuda")]
            grid.x.spacing,
            mass,
            v_ext,
            v_int,
            e_int,
            Array1::<Complex<f64>>::zeros(size_x),
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System1D1C>::new(&grid, &comps)?;

        Ok(Self {
            grid,
            comps,
            #[cfg(feature = "cuda")]
            gpu,
            #[cfg(feature = "cuda")]
            initialization_backend: Default::default(),
            #[cfg(feature = "cuda")]
            observables_backend: Default::default(),
            ground_state_method: None,
            imaginary_time: 0.0,
            real_time: 0.0,
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_trap<F>(&mut self, trap: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.c1.v_ext = Arc::new(trap);
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_interaction_potential<F>(&mut self, interaction_potential: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.c1.v_int = Arc::new(interaction_potential);
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_interaction_energy_density<F>(
        &mut self,
        interaction_energy_density: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    pub fn order_parameter(&mut self) -> Result<ArrayView1<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(self.comps.c1.psi.view())
    }

    pub fn order_parameter_owned(&mut self) -> Result<Array1<Complex<f64>>> {
        Ok(self.order_parameter()?.to_owned())
    }
}
