mod cpu;
mod display;
#[cfg(feature = "cuda")]
mod gpu;
mod sys_1d1c;
mod sys_1d2c;
mod sys_2d1c;
mod sys_2d2c;
mod sys_3d1c;
mod sys_3d2c;

use crate::condensate::Condensate;
use crate::system::System;

#[cfg(feature = "cuda")]
pub(crate) use gpu::{
    MOMENTUM_QUANTITIES_COUNT_1D1C, MOMENTUM_QUANTITIES_COUNT_1D2C,
    MOMENTUM_QUANTITIES_COUNT_2D1C, MOMENTUM_QUANTITIES_COUNT_2D2C,
    MOMENTUM_QUANTITIES_COUNT_3D1C, MOMENTUM_QUANTITIES_COUNT_3D2C,
    POSITION_QUANTITIES_COUNT_1D1C, POSITION_QUANTITIES_COUNT_1D2C,
    POSITION_QUANTITIES_COUNT_2D1C, POSITION_QUANTITIES_COUNT_2D2C,
    POSITION_QUANTITIES_COUNT_3D1C, POSITION_QUANTITIES_COUNT_3D2C,
    ReductionWorkspace, ResidualQuantities,
};

pub use sys_1d1c::Observables1D1C;
pub use sys_1d2c::{ComponentObservables1D, Observables1D2C};
pub use sys_2d1c::Observables2D1C;
pub use sys_2d2c::{ComponentObservables2D, Observables2D2C};
pub use sys_3d1c::Observables3D1C;
pub use sys_3d2c::{ComponentObservables3D, Observables3D2C};

pub type Observables<S> = <S as System>::Observables;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ObservablesBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Gpu,
    #[default]
    Auto,
}

impl<S: System> Condensate<S> {
    pub fn set_observables_backend(&mut self, backend: ObservablesBackend) {
        #[cfg(feature = "cuda")]
        {
            self.observables_backend = backend;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = backend;
    }
}
