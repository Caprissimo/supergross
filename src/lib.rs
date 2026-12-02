//! Gross–Pitaevskii solvers for cold-atom systems.
//!
//! ## Choose your system
//!
//! - [One-dimensional, single-component system on a Cartesian grid](Condensate1D1C)
//! - [One-dimensional, two-component system on a Cartesian grid](Condensate1D2C)
//! - [Two-dimensional, single-component system on a Cartesian grid](Condensate2D1C)
//! - [Two-dimensional, two-component system on a Cartesian grid](Condensate2D2C)
//! - [Three-dimensional, single-component system on a Cartesian grid](Condensate3D1C)
//! - [Three-dimensional, two-component system on a Cartesian grid](Condensate3D2C)

#![warn(missing_docs)]

pub mod closure;
mod components;
mod condensate;
mod dipolar;
mod error;
mod evolve;
mod frame;
mod grid;
mod ground_state;
mod initialization;
#[cfg(feature = "cuda")]
mod kernels;
mod monitor;
mod numerics;
mod observables;
mod operators;
#[cfg(feature = "plot")]
mod plot;
mod system;
mod validation;
mod workspace;

pub use components::ComponentId;
pub use condensate::{
    Condensate, CondensateConfig1D1C, CondensateConfig1D2C,
    CondensateConfig2D1C, CondensateConfig2D2C, CondensateConfig3D1C,
    CondensateConfig3D2C,
};
pub use error::SupergrossError;
pub use evolve::EvolveMethod;
pub use ground_state::{
    AdaptiveResidualConvergence, Constraint, Constraint3D, ConvergenceStatus,
    GroundStateMethod,
};
pub use initialization::InitializationBackend;
pub use monitor::{
    EvolveInfo, GroundStateInfo, MonitorConfig, MonitorInterval, Record,
};
pub use observables::{
    ComponentObservables1D, ComponentObservables2D, ComponentObservables3D,
    Observables, Observables1D1C, Observables1D2C, Observables2D1C,
    Observables2D2C, Observables3D1C, Observables3D2C, ObservablesBackend,
};
#[cfg(feature = "plot")]
pub use plot::AxisScale;
pub use system::{
    System1D1C, System1D2C, System2D1C, System2D2C, System3D1C, System3D2C,
};

/// A one-dimensional, single-component condensate on a Cartesian grid.
///
/// Configure the condensate with [`CondensateConfig1D1C`].
/// See [`Observables1D1C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate1D1C = Condensate<System1D1C>;

/// A one-dimensional, two-component condensate on a Cartesian grid.
///
/// Configure the condensate with [`CondensateConfig1D2C`].
/// See [`Observables1D2C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate1D2C = Condensate<System1D2C>;

/// A two-dimensional, single-component condensate on a Cartesian grid.
///
/// Configure the condensate with [`CondensateConfig2D1C`].
/// See [`Observables2D1C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate2D1C = Condensate<System2D1C>;

/// A two-dimensional, two-component condensate on a Cartesian grid.
///
/// Configure the condensate with [`CondensateConfig2D2C`].
/// See [`Observables2D2C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate2D2C = Condensate<System2D2C>;

/// A three-dimensional, single-component condensate on a Cartesian grid.
///
/// Configure the condensate with [`CondensateConfig3D1C`].
/// See [`Observables3D1C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate3D1C = Condensate<System3D1C>;

/// A three-dimensional, two-component condensate on a Cartesian grid.
///
/// Configure the condensate with [`CondensateConfig3D2C`].
/// See [`Observables3D2C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate3D2C = Condensate<System3D2C>;
