use std::sync::Arc;

use ndarray::{Array1, ArrayView1, Zip};
use num_complex::Complex;

use crate::components::{ComponentId, TwoComponents};
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid1D;
use crate::numerics::normalize_component;
use crate::system::{Interaction2C, System1D2C, Trap1D};
use crate::validation::{axis_point_count, positive_finite};

impl Condensate<System1D2C> {
    pub fn new(
        size_x_pow: u32,
        lx: f64,
        normalization: (f64, f64),
        mass: (f64, f64),
    ) -> Result<Self> {
        let size_x = axis_point_count("size_x_pow", size_x_pow)?;
        positive_finite("lx", lx)?;
        let (normalization1, normalization2) = normalization;
        positive_finite("normalization1", normalization1)?;
        positive_finite("normalization2", normalization2)?;
        let (mass1, mass2) = mass;
        positive_finite("mass1", mass1)?;
        positive_finite("mass2", mass2)?;
        let grid = Grid1D::new(size_x, lx);

        let v_ext1: Trap1D = Arc::new(|_, _| 0.0);
        let v_ext2: Trap1D = Arc::new(|_, _| 0.0);
        let v_int1: Interaction2C = Arc::new(|_, _| 0.0);
        let v_int2: Interaction2C = Arc::new(|_, _| 0.0);
        let e_int: Interaction2C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let mut psi1 = Zip::from(&grid.x.pos).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });
        normalize_component(&mut psi1, grid.x.spacing, normalization1)?;

        let x0 = 0.1 * grid.x.length;
        let mut psi2 = Zip::from(&grid.x.pos).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });
        normalize_component(&mut psi2, grid.x.spacing, normalization2)?;

        let comps = TwoComponents::new(
            (psi1, psi2),
            (normalization1, normalization2),
            #[cfg(feature = "cuda")]
            grid.x.spacing,
            (mass1, mass2),
            (v_ext1, v_ext2),
            (v_int1, v_int2),
            e_int,
            Array1::<Complex<f64>>::zeros(size_x),
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System1D2C>::new(&grid, &comps)?;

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
    pub fn set_trap<F>(&mut self, component: ComponentId, trap: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        match component {
            ComponentId::First => self.comps.c1.v_ext = Arc::new(trap),
            ComponentId::Second => self.comps.c2.v_ext = Arc::new(trap),
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_interaction_potential<F>(
        &mut self,
        component: ComponentId,
        interaction_potential: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        match component {
            ComponentId::First => {
                self.comps.c1.v_int = Arc::new(interaction_potential)
            }
            ComponentId::Second => {
                self.comps.c2.v_int = Arc::new(interaction_potential)
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    pub fn set_interaction_energy_density<F>(
        &mut self,
        interaction_energy_density: F,
    ) where
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    pub fn order_parameter(
        &self,
        component: ComponentId,
    ) -> ArrayView1<'_, Complex<f64>> {
        match component {
            ComponentId::First => self.comps.c1.psi.view(),
            ComponentId::Second => self.comps.c2.psi.view(),
        }
    }

    pub fn order_parameter_owned(
        &self,
        component: ComponentId,
    ) -> Array1<Complex<f64>> {
        match component {
            ComponentId::First => self.comps.c1.psi.to_owned(),
            ComponentId::Second => self.comps.c2.psi.to_owned(),
        }
    }
}
