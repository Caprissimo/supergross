use std::sync::Arc;

use ndarray::Array1;
use num_complex::Complex;

use crate::components::OneComponent;
use crate::grid::Grid1D;

pub trait System {
    type Grid;
    type Components;
}

pub struct System1D1C;

pub type Trap1D = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;

pub type Interaction1C = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;

impl System for System1D1C {
    type Grid = Grid1D;
    type Components = OneComponent<Array1<Complex<f64>>, Trap1D, Interaction1C>;
}
