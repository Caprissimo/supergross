use std::sync::Arc;

use ndarray::{Array2, ArrayView2, Zip};
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
#[cfg(feature = "cuda")]
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::grid::Grid2D;
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System2D1C, Trap2D};
use crate::validation::{axis_point_count, positive_finite};

impl Condensate<System2D1C> {
    pub fn new(
        shape_pow: (u32, u32),
        l: (f64, f64),
        normalization: f64,
        mass: f64,
    ) -> Result<Self> {
        let (size_x_pow, size_y_pow) = shape_pow;
        let size_x = axis_point_count("size_x_pow", size_x_pow)?;
        let size_y = axis_point_count("size_y_pow", size_y_pow)?;
        let (lx, ly) = l;
        positive_finite("lx", lx)?;
        positive_finite("ly", ly)?;
        positive_finite("normalization", normalization)?;
        positive_finite("mass", mass)?;
        let grid = Grid2D::new((size_x, size_y), l);

        let v_ext: Trap2D = Arc::new(|(_, _), _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);
        let e_int: Interaction1C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * grid.x.length;
        let y0 = 0.1 * grid.y.length;
        let mut psi = Zip::from(ndarray::indices((grid.x.size, grid.y.size)))
            .par_map_collect(|(i, j)| {
                let x = grid.x.pos[i];
                let y = grid.y.pos[j];
                let exponent = -0.5 * ((x / x0).powi(2) + (y / y0).powi(2));
                Complex::new(exponent.exp(), 0.0)
            });
        normalize_component(&mut psi, grid.dxdy, normalization)?;

        let comps = OneComponent::new(
            psi,
            normalization,
            #[cfg(feature = "cuda")]
            grid.dxdy,
            mass,
            v_ext,
            v_int,
            e_int,
            Array2::<Complex<f64>>::zeros((size_x, size_y)),
        );

        #[cfg(feature = "cuda")]
        let gpu = SystemGpu::<System2D1C>::new(&grid, &comps)?;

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
        F: Fn((f64, f64), f64) -> f64 + Send + Sync + 'static,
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

    pub fn order_parameter(&mut self) -> Result<ArrayView2<'_, Complex<f64>>> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        Ok(self.comps.c1.psi.view())
    }

    pub fn order_parameter_owned(&mut self) -> Result<Array2<Complex<f64>>> {
        Ok(self.order_parameter()?.to_owned())
    }
}
