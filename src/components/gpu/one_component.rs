use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Dimension;

use crate::error::Result;

use super::super::cpu::OneComponent;
use super::ComponentsGpu;
use super::component::{ComponentGpu, copy_psi_dtoh, copy_psi_htod};

pub struct OneComponentGpu {
    pub(crate) c1: ComponentGpu,
    pub(crate) e_int: String,
    pub(crate) workspace: CudaSlice<double2>,
    pub(crate) workspace_2: CudaSlice<double2>,
}

impl OneComponentGpu {
    pub(crate) fn new<D: Dimension, Ext, Int>(
        comps: &OneComponent<D, Ext, Int>,
        v_ext: String,
        v_int: String,
        e_int: String,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            c1: ComponentGpu::new(&comps.c1, v_ext, v_int, stream)?,
            e_int,
            workspace: stream.alloc_zeros(comps.c1.psi.len())?,
            workspace_2: stream.alloc_zeros(comps.c1.psi.len())?,
        })
    }

    pub(crate) fn kernel_source(&self, template: &str) -> String {
        template
            .replace("__TRAP_POTENTIAL__", &self.c1.v_ext)
            .replace("__INTERACTION_POTENTIAL__", &self.c1.v_int)
            .replace("__INTERACTION_ENERGY_DENSITY__", &self.e_int)
    }
}

impl<D: Dimension, Ext, Int> ComponentsGpu<OneComponent<D, Ext, Int>>
    for OneComponentGpu
{
    fn psi_htod(
        &mut self,
        comps: &OneComponent<D, Ext, Int>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        copy_psi_htod(&comps.c1.psi, &mut self.c1.psi, stream)
    }

    fn psi_dtoh(
        &self,
        comps: &mut OneComponent<D, Ext, Int>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        copy_psi_dtoh(&self.c1.psi, &mut comps.c1.psi, stream)
    }
}
