use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Ix1;

use crate::error::Result;
use crate::system::{Interaction1C, Trap1D};

use super::super::cpu::OneComponent;
use super::component::ComponentGpu;

pub(crate) struct OneComponentGpu {
    pub(crate) c1: ComponentGpu,
    pub(crate) workspace: CudaSlice<double2>,
}

impl OneComponentGpu {
    pub(crate) fn new(
        comps: &OneComponent<Ix1, Trap1D, Interaction1C>,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            c1: ComponentGpu::new(&comps.c1, stream)?,
            workspace: stream.alloc_zeros(comps.c1.psi.len())?,
        })
    }
}
