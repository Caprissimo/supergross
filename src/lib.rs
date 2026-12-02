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
