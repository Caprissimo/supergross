use std::sync::Arc;

use ndarray::Array1;
use num_complex::Complex;

use crate::components::OneComponent;
use crate::condensate::Condensate;
use crate::grid::Grid1D;
use crate::system::{Interaction1C, System1D1C, Trap1D};

impl Condensate<System1D1C> {
    pub fn new(nx_pow: u32, lx: f64, normalization: f64, mass: f64) -> Self {
        let nx = 1usize << nx_pow;
        let grid = Grid1D::new(nx, lx);

        let v_ext: Trap1D = Arc::new(|_, _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);
        let e_int: Interaction1C = Arc::new(|_, _| 0.0);

        let comps = OneComponent::new(
            Array1::<Complex<f64>>::zeros(nx),
            normalization,
            mass,
            v_ext,
            v_int,
            e_int,
        );

        let mut condensate = Self {
            grid,
            comps,
            ground_state_method: None,
            imaginary_time: 0.0,
            real_time: 0.0,
        };

        let x0 = 0.1 * lx;
        condensate.initialize_psi(|x| {
            Complex::new((-0.5 * (x / x0).powi(2)).exp(), 0.0)
        });

        condensate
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
}
