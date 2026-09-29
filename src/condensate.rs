mod sys_1d1c;

use crate::ground_state::GroundStateMethod;
use crate::system::System;

pub struct Condensate<S: System> {
    pub(crate) grid: S::Grid,
    pub(crate) comps: S::Components,

    pub(crate) ground_state_method: Option<GroundStateMethod>,

    pub(crate) imaginary_time: f64,
    pub(crate) real_time: f64,
}
