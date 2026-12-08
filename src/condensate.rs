mod cpu;
#[cfg(feature = "cuda")]
pub(crate) mod gpu;
mod slice;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

pub use cpu::{
    CondensateConfig1D1C, CondensateConfig1D2C, CondensateConfig2D1C,
    CondensateConfig2D2C, CondensateConfig3D1C, CondensateConfig3D2C,
};

pub use slice::Slice;

use crate::evolve::EvolveMethod;
use crate::ground_state::GroundStateMethod;
#[cfg(feature = "cuda")]
use crate::initialization::InitializationBackend;
use crate::monitor::{EvolveInfo, GroundStateInfo, Monitor};
use crate::observables::Observables;
#[cfg(feature = "cuda")]
use crate::observables::ObservablesBackend;
use crate::system::System;

/// A condensate for a system specified by the system type `S`.
///
/// The system type determines properties such as the dimension and number of
/// components. See [Choose your system](crate#choose-your-system) for the
/// currently available systems.
pub struct Condensate<S: System> {
    pub(crate) grid: S::Grid,
    pub(crate) comps: S::Components,
    pub(crate) workspace: S::Workspace,

    pub(crate) frame: Option<S::Frame>,
    pub(crate) dipolar_interaction: Option<S::DipolarInteraction>,
    pub(crate) ground_state_constraint: Option<S::GroundStateConstraint>,

    pub(crate) imaginary_time: f64,
    pub(crate) real_time: f64,

    pub(crate) slice: Option<Slice>,

    pub(crate) ground_state_method: Option<GroundStateMethod>,
    pub(crate) evolve_method: Option<EvolveMethod>,

    pub(crate) ground_state_monitor:
        Option<Monitor<GroundStateInfo, Observables<S>>>,
    pub(crate) evolve_monitor: Option<Monitor<EvolveInfo, Observables<S>>>,

    #[cfg(feature = "cuda")]
    pub(crate) gpu: gpu::SystemGpu<S>,
    #[cfg(feature = "cuda")]
    pub(crate) initialization_backend: InitializationBackend,
    #[cfg(feature = "cuda")]
    pub(crate) observables_backend: ObservablesBackend,
}

impl<S: System> Condensate<S> {
    /// Returns the current imaginary time.
    pub fn imaginary_time(&self) -> f64 {
        self.imaginary_time
    }

    /// Sets the imaginary time.
    pub fn set_imaginary_time(&mut self, time: f64) {
        self.imaginary_time = time;
    }

    /// Returns the current real time.
    pub fn real_time(&self) -> f64 {
        self.real_time
    }

    /// Sets the real time.
    pub fn set_real_time(&mut self, time: f64) {
        self.real_time = time;
    }
}
