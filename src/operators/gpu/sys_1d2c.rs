use super::{build_kinetic_operator_1d, build_kinetic_operator_complex_1d};

use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        operator_c1: &mut CudaSlice<f64>,
        operator_c2: &mut CudaSlice<f64>,
        step: f64,
        velocity: f64,
    ) -> Result<()> {
        build_kinetic_operator_1d(
            &self.gpu.grid.x.mom,
            operator_c1,
            step,
            self.comps.c1.mass_inv,
            velocity,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )?;

        build_kinetic_operator_1d(
            &self.gpu.grid.x.mom,
            operator_c2,
            step,
            self.comps.c2.mass_inv,
            velocity,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )
    }

    pub(crate) fn build_kinetic_operator_complex_gpu(
        &self,
        operator_c1: &mut CudaSlice<double2>,
        operator_c2: &mut CudaSlice<double2>,
        step: f64,
        velocity: f64,
    ) -> Result<()> {
        build_kinetic_operator_complex_1d(
            &self.gpu.grid.x.mom,
            operator_c1,
            step,
            self.comps.c1.mass_inv,
            velocity,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator_complex,
        )?;

        build_kinetic_operator_complex_1d(
            &self.gpu.grid.x.mom,
            operator_c2,
            step,
            self.comps.c2.mass_inv,
            velocity,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator_complex,
        )
    }

    pub(crate) fn apply_gp_operator_gpu(
        &mut self,
        component: ComponentId,
        time: f64,
        velocity: f64,
    ) -> Result<()> {
        let gp_potential =
            self.gpu.kernels.operators.gp_potential.as_ref().unwrap();

        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let selected = match component {
            ComponentId::First => &self.gpu.comps.c1,
            ComponentId::Second => &self.gpu.comps.c2,
        };
        let first = component == ComponentId::First;

        fft_z2z_into(
            &selected.psi,
            &mut self.gpu.comps.workspace,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Forward,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(
                    &self.gpu.kernels.operators.apply_kinetic_operator,
                )
                .arg(&mut self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.mom)
                .arg(&mass_inv)
                .arg(&velocity)
                .arg(&self.grid.grid_size_inv)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.workspace,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Inverse,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(gp_potential)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.comps.c2.psi)
                .arg(&mut self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.pos)
                .arg(&time)
                .arg(&first)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
