use std::convert::Infallible;
use std::sync::Arc;

use ndarray::{Ix1, Ix2, Ix3};

use crate::components::{OneComponent, TwoComponents};
#[cfg(feature = "cuda")]
use crate::components::{OneComponentGpu, TwoComponentsGpu};
use crate::dipolar::DipolarInteraction3D1C;
use crate::frame::{MovingFrame1D, RotatingFrame2D, RotatingFrame3D};
use crate::grid::{Grid1D, Grid2D, Grid3D};
#[cfg(feature = "cuda")]
use crate::grid::{Grid1DGpu, Grid2DGpu, Grid3DGpu};
use crate::ground_state::{ConstraintScalar, ConstraintVector3};
#[cfg(feature = "cuda")]
use crate::kernels::{
    Kernels1D1C, Kernels1D2C, Kernels2D1C, Kernels2D2C, Kernels3D1C,
    Kernels3D2C,
};
use crate::observables::{
    Observables1D1C, Observables1D2C, Observables2D1C, Observables2D2C,
    Observables3D1C, Observables3D2C,
};
use crate::workspace::{
    Workspace1D1C, Workspace1D2C, Workspace2D1C, Workspace2D2C, Workspace3D1C,
    Workspace3D2C,
};

pub trait System {
    type Grid;
    type Components;
    type Workspace;

    type Frame;
    type DipolarInteraction;
    type GroundStateConstraint;

    type Observables;

    #[cfg(feature = "cuda")]
    type GridGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu;
    #[cfg(feature = "cuda")]
    type Kernels;
}

/// System marker for a [one-dimensional, single-component condensate on a Cartesian grid](crate::Condensate1D1C).
pub struct System1D1C;
/// System marker for a [one-dimensional, two-component condensate on a Cartesian grid](crate::Condensate1D2C).
pub struct System1D2C;
/// System marker for a [two-dimensional, single-component condensate on a Cartesian grid](crate::Condensate2D1C).
pub struct System2D1C;
/// System marker for a [two-dimensional, two-component condensate on a Cartesian grid](crate::Condensate2D2C).
pub struct System2D2C;
/// System marker for a [three-dimensional, single-component condensate on a Cartesian grid](crate::Condensate3D1C).
pub struct System3D1C;
/// System marker for a [three-dimensional, two-component condensate on a Cartesian grid](crate::Condensate3D2C).
pub struct System3D2C;

pub type Trap1D = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;
pub type Trap2D = Arc<dyn Fn((f64, f64), f64) -> f64 + Send + Sync>;
pub type Trap3D = Arc<dyn Fn((f64, f64, f64), f64) -> f64 + Send + Sync>;
pub type Interaction1C = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;
pub type Interaction2C = Arc<dyn Fn((f64, f64), f64) -> f64 + Send + Sync>;

impl System for System1D1C {
    type Grid = Grid1D;
    type Components = OneComponent<Ix1, Trap1D, Interaction1C>;
    type Workspace = Workspace1D1C;

    type Frame = MovingFrame1D;
    type DipolarInteraction = Infallible;
    type GroundStateConstraint = ConstraintScalar;

    type Observables = Observables1D1C;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid1DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = OneComponentGpu;
    #[cfg(feature = "cuda")]
    type Kernels = Kernels1D1C;
}

impl System for System1D2C {
    type Grid = Grid1D;
    type Components = TwoComponents<Ix1, Trap1D, Interaction2C>;
    type Workspace = Workspace1D2C;

    type Frame = MovingFrame1D;
    type DipolarInteraction = Infallible;
    type GroundStateConstraint = ConstraintScalar;

    type Observables = Observables1D2C;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid1DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = TwoComponentsGpu;
    #[cfg(feature = "cuda")]
    type Kernels = Kernels1D2C;
}

impl System for System2D1C {
    type Grid = Grid2D;
    type Components = OneComponent<Ix2, Trap2D, Interaction1C>;
    type Workspace = Workspace2D1C;

    type Frame = RotatingFrame2D;
    type DipolarInteraction = Infallible;
    type GroundStateConstraint = ConstraintScalar;

    type Observables = Observables2D1C;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid2DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = OneComponentGpu;
    #[cfg(feature = "cuda")]
    type Kernels = Kernels2D1C;
}

impl System for System2D2C {
    type Grid = Grid2D;
    type Components = TwoComponents<Ix2, Trap2D, Interaction2C>;
    type Workspace = Workspace2D2C;

    type Frame = RotatingFrame2D;
    type DipolarInteraction = Infallible;
    type GroundStateConstraint = ConstraintScalar;

    type Observables = Observables2D2C;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid2DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = TwoComponentsGpu;
    #[cfg(feature = "cuda")]
    type Kernels = Kernels2D2C;
}

impl System for System3D1C {
    type Grid = Grid3D;
    type Components = OneComponent<Ix3, Trap3D, Interaction1C>;
    type Workspace = Workspace3D1C;

    type Frame = RotatingFrame3D;
    type DipolarInteraction = DipolarInteraction3D1C;
    type GroundStateConstraint = ConstraintVector3;

    type Observables = Observables3D1C;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid3DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = OneComponentGpu;
    #[cfg(feature = "cuda")]
    type Kernels = Kernels3D1C;
}

impl System for System3D2C {
    type Grid = Grid3D;
    type Components = TwoComponents<Ix3, Trap3D, Interaction2C>;
    type Workspace = Workspace3D2C;

    type Frame = RotatingFrame3D;
    type DipolarInteraction = Infallible;
    type GroundStateConstraint = ConstraintVector3;

    type Observables = Observables3D2C;

    #[cfg(feature = "cuda")]
    type GridGpu = Grid3DGpu;
    #[cfg(feature = "cuda")]
    type ComponentsGpu = TwoComponentsGpu;
    #[cfg(feature = "cuda")]
    type Kernels = Kernels3D2C;
}
