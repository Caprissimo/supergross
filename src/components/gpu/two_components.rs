use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::Dimension;

use crate::error::Result;

use super::super::cpu::TwoComponents;
use super::ComponentsGpu;
use super::component::{ComponentGpu, copy_psi_dtoh, copy_psi_htod};

pub struct TwoComponentsGpu {
    pub(crate) c1: ComponentGpu,
    pub(crate) c2: ComponentGpu,
    pub(crate) e_int: String,
    pub(crate) workspace: CudaSlice<double2>,
}

impl TwoComponentsGpu {
    pub(crate) fn new<D: Dimension, Ext, Int>(
        comps: &TwoComponents<D, Ext, Int>,
        (v_ext1, v_ext2): (String, String),
        (v_int1, v_int2): (String, String),
        e_int: String,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        Ok(Self {
            c1: ComponentGpu::new(&comps.c1, v_ext1, v_int1, stream)?,
            c2: ComponentGpu::new(&comps.c2, v_ext2, v_int2, stream)?,
            e_int,
            workspace: stream.alloc_zeros(comps.c1.psi.len())?,
        })
    }

    pub(crate) fn kernel_source(&self, template: &str) -> String {
        template
            .replace("__TRAP_POTENTIAL_1__", &self.c1.v_ext)
            .replace("__INTERACTION_POTENTIAL_1__", &self.c1.v_int)
            .replace("__TRAP_POTENTIAL_2__", &self.c2.v_ext)
            .replace("__INTERACTION_POTENTIAL_2__", &self.c2.v_int)
            .replace("__INTERACTION_ENERGY_DENSITY__", &self.e_int)
    }
}

impl<D: Dimension, Ext, Int> ComponentsGpu<TwoComponents<D, Ext, Int>>
    for TwoComponentsGpu
{
    fn psi_htod(
        &mut self,
        comps: &TwoComponents<D, Ext, Int>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        copy_psi_htod(&comps.c1.psi, &mut self.c1.psi, stream)?;
        copy_psi_htod(&comps.c2.psi, &mut self.c2.psi, stream)
    }

    fn psi_dtoh(
        &self,
        comps: &mut TwoComponents<D, Ext, Int>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        copy_psi_dtoh(&self.c1.psi, &mut comps.c1.psi, stream)?;
        copy_psi_dtoh(&self.c2.psi, &mut comps.c2.psi, stream)
    }
}
