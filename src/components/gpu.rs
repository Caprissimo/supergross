mod component;
mod one_component;
mod two_components;

pub(crate) use one_component::OneComponentGpu;
pub(crate) use two_components::TwoComponentsGpu;

use std::sync::Arc;

use cudarc::driver::CudaStream;

use crate::error::Result;

pub trait ComponentsGpu<Host> {
    fn psi_htod(
        &mut self,
        comps: &Host,
        stream: &Arc<CudaStream>,
    ) -> Result<()>;
    fn psi_dtoh(
        &self,
        comps: &mut Host,
        stream: &Arc<CudaStream>,
    ) -> Result<()>;
    fn operator_source(&self, template: &str) -> String;
}
