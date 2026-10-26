use crate::condensate::Condensate;
use crate::error::Result;
use crate::ground_state::{ConvergenceStatus, ResidualConvergence};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn ground_state_ssf2gpu(
        &mut self,
        dt: f64,
        max_iter: usize,
        convergence: Option<ResidualConvergence>,
    ) -> Result<ConvergenceStatus> {
        todo!("Implement this");
    }
}
