use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Dimension;

use crate::error::Result;

use super::super::cpu::OneComponent;
use super::component::ComponentGpu;

pub(crate) struct OneComponentGpu {
    pub(crate) c1: ComponentGpu,
    pub(crate) workspace: CudaSlice<double2>,
}

impl OneComponentGpu {
    pub(crate) fn new<D: Dimension, Ext, Int>(
        comps: &OneComponent<D, Ext, Int>,
        v_ext: String,
        v_int: String,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            c1: ComponentGpu::new(&comps.c1, v_ext, v_int, stream)?,
            workspace: stream.alloc_zeros(comps.c1.psi.len())?,
        })
    }
}
