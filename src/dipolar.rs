mod sys_3d1c;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System;

pub use sys_3d1c::{DipolarConfig3D1C, DipolarState3D1C};

pub type DipolarConfig<S> = <S as System>::DipolarConfig;
pub(crate) type DipolarState<S> = <S as System>::DipolarState;

pub trait SystemDipolar: System {
    fn new_dipolar_state(
        config: &Self::DipolarConfig,
        grid: &Self::Grid,
    ) -> Result<Self::DipolarState>;
}

pub(crate) struct DipolarInteraction<S: System> {
    pub(crate) config: DipolarConfig<S>,
    pub(crate) state: DipolarState<S>,
}

impl<S: SystemDipolar> DipolarInteraction<S> {
    pub(crate) fn new(
        config: DipolarConfig<S>,
        grid: &S::Grid,
    ) -> Result<Self> {
        let state = S::new_dipolar_state(&config, grid)?;
        Ok(Self { config, state })
    }
}

impl<S: SystemDipolar> Condensate<S> {
    pub fn set_dipolar_interaction(
        &mut self,
        config: DipolarConfig<S>,
    ) -> Result<()> {
        self.dipolar_interaction =
            Some(DipolarInteraction::new(config, &self.grid)?);
        Ok(())
    }

    pub fn clear_dipolar_interaction(&mut self) {
        self.dipolar_interaction = None;
    }
}
