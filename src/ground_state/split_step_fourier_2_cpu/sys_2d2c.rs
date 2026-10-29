use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{ConvergenceStatus, ResidualConvergence};
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    pub(crate) fn ground_state_ssf2cpu(
        &mut self,
        _dt: f64,
        _max_iter: usize,
        _convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        todo!()
    }
}
