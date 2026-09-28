use std::sync::Arc;

use ndarray::Array1;
use num_complex::Complex;

use crate::components::OneComponent;
use crate::grid::Grid1D;
use crate::ground_state::GroundStateMethod;
use crate::system::{Interaction1C, System, System1D1C, Trap1D};

pub struct Condensate<S: System> {
    pub(crate) system: S,
    pub(crate) grid: S::Grid,
    pub(crate) comps: S::Components,

    pub(crate) ground_state_method: Option<GroundStateMethod>,
}

impl Condensate<System1D1C> {
    pub fn new(nx_pow: u32, lx: f64, norm: f64, mass: f64) -> Self {
        let nx = 1usize << nx_pow;
        let grid = Grid1D::new(nx, lx);

        let v_ext: Trap1D = Arc::new(|_, _| 0.0);
        let v_int: Interaction1C = Arc::new(|_, _| 0.0);

        let comps = OneComponent::new(
            Array1::<Complex<f64>>::zeros(nx),
            norm,
            mass,
            v_ext,
            v_int,
        );

        Self {
            system: System1D1C,
            grid,
            comps,
            ground_state_method: None,
        }
    }

    pub fn set_trap<F>(&mut self, trap: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.v_ext = Arc::new(trap);
    }

    pub fn set_interaction<F>(&mut self, interaction: F)
    where
        F: Fn(f64, f64) -> f64 + Send + Sync + 'static,
    {
        self.comps.v_int = Arc::new(interaction);
    }
}
