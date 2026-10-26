use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Dimension;

use crate::error::Result;

use super::super::cpu::TwoComponents;
use super::component::ComponentGpu;

pub(crate) struct TwoComponentsGpu {
    pub(crate) c1: ComponentGpu,
    pub(crate) c2: ComponentGpu,
    pub(crate) workspace: CudaSlice<double2>,
}

impl TwoComponentsGpu {
    pub(crate) fn new<D: Dimension, Ext, Int>(
        comps: &TwoComponents<D, Ext, Int>,
        (v_ext1, v_ext2): (String, String),
        (v_int1, v_int2): (String, String),
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            c1: ComponentGpu::new(&comps.c1, v_ext1, v_int1, stream)?,
            c2: ComponentGpu::new(&comps.c2, v_ext2, v_int2, stream)?,
            workspace: stream.alloc_zeros(comps.c1.psi.len())?,
        })
    }
}
