use std::sync::Arc;

use ndarray::{Ix1, Ix2, Ix3};

use crate::components::{OneComponent, TwoComponents};
#[cfg(feature = "cuda")]
use crate::components::{OneComponentGpu, TwoComponentsGpu};
use crate::grid::{Grid1D, Grid2D, Grid3D};
#[cfg(feature = "cuda")]
use crate::grid::{Grid1DGpu, Grid2DGpu, Grid3DGpu};

pub trait System {
    type Grid;
    type Components;

    #[cfg(feature = "cuda")]
    type GridGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu;
}

pub struct System1D1C;
pub struct System1D2C;
pub struct System2D1C;
pub struct System2D2C;
pub struct System3D1C;
pub struct System3D2C;

pub type Trap1D = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;
pub type Trap2D = Arc<dyn Fn((f64, f64), f64) -> f64 + Send + Sync>;
pub type Trap3D = Arc<dyn Fn((f64, f64, f64), f64) -> f64 + Send + Sync>;
pub type Interaction1C = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;
pub type Interaction2C = Arc<dyn Fn((f64, f64), f64) -> f64 + Send + Sync>;

impl System for System1D1C {
    type Grid = Grid1D;
    type Components = OneComponent<Ix1, Trap1D, Interaction1C>;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid1DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = OneComponentGpu;
}

impl System for System1D2C {
    type Grid = Grid1D;
    type Components = TwoComponents<Ix1, Trap1D, Interaction2C>;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid1DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = TwoComponentsGpu;
}

impl System for System2D1C {
    type Grid = Grid2D;
    type Components = OneComponent<Ix2, Trap2D, Interaction1C>;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid2DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = OneComponentGpu;
}

impl System for System2D2C {
    type Grid = Grid2D;
    type Components = TwoComponents<Ix2, Trap2D, Interaction2C>;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid2DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = TwoComponentsGpu;
}

impl System for System3D1C {
    type Grid = Grid3D;
    type Components = OneComponent<Ix3, Trap3D, Interaction1C>;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid3DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = OneComponentGpu;
}

impl System for System3D2C {
    type Grid = Grid3D;
    type Components = TwoComponents<Ix3, Trap3D, Interaction2C>;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid3DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = TwoComponentsGpu;
}
