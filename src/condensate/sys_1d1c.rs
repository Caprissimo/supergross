use std::sync::Arc;

use ndarray::{Array1, ArrayView1, Zip};
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::grid::Grid1D;
use crate::numerics::normalize_component;
use crate::system::{Interaction1C, System1D1C, Trap1D};

impl Condensate<System1D1C> {
    pub fn new(
        nx_pow: u32,
        lx: f64,
        normalization: f64,
        mass: f64,
    ) -> Result<Self> {
        if nx_pow >= usize::BITS - 1 {
            return Err(SupergrossError::InvalidArgument {
                name: "nx_pow",
                reason: "is too large for this platform",
            });
        }
        let nx = 1usize << nx_pow;
        for (name, value) in
            [("lx", lx), ("normalization", normalization), ("mass", mass)]
        {
            if !value.is_finite() || value <= 0.0 {
                return Err(SupergrossError::InvalidArgument {
                    name,
                    reason: "must be finite and positive",
                });
            }
        }
        let grid = Grid1D::new(nx, lx);

        let v_ext: Trap1D = Arc::new(|_, _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);
        let e_int: Interaction1C = Arc::new(|_, _| 0.0);

        let x0 = 0.1 * lx;
        let mut psi = Zip::from(&grid.x).par_map_collect(|&x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });

        normalize_component(&mut psi, grid.dx, normalization)?;

        let comps = OneComponent::new(
            psi,
            Array1::<Complex<f64>>::zeros(nx),
            normalization,
            mass,
            v_ext,
            v_int,
            e_int,
        );

        Ok(Self {
            grid,
            comps,
            ground_state_method: None,
            imaginary_time: 0.0,
            real_time: 0.0,
        })
    }

    pub fn set_trap<F>(&mut self, trap: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.v_ext = Arc::new(trap);
    }

    pub fn set_interaction_potential<F>(&mut self, interaction_potential: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.v_int = Arc::new(interaction_potential);
    }

    pub fn set_interaction_energy_density<F>(
        &mut self,
        interaction_energy_density: F,
    ) where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.e_int = Arc::new(interaction_energy_density);
    }

    pub fn order_parameter(&self) -> ArrayView1<'_, Complex<f64>> {
        self.comps.psi.view()
    }

    pub fn order_parameter_owned(&self) -> Array1<Complex<f64>> {
        self.comps.psi.to_owned()
    }
}
