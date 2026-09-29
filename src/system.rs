use std::sync::Arc;

use ndarray::Ix1;

use crate::components::OneComponent;
use crate::grid::Grid1D;

pub trait System {
    type Grid;
    type Components;
}

pub struct System1D1C;

pub type Trap1D = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;

pub type InteractionPotential1C = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;
pub type InteractionEnergyDensity1C =
    Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;

impl System for System1D1C {
    type Grid = Grid1D;
    type Components = OneComponent<
        Ix1,
        Trap1D,
        InteractionPotential1C,
        InteractionEnergyDensity1C,
    >;
}
