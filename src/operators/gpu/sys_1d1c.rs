use super::{build_kinetic_operator_1d, build_kinetic_operator_complex_1d};

use cudarc::cufft::{FftDirection, sys::double2};
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        operator: &mut CudaSlice<f64>,
        step: f64,
        velocity: f64,
    ) -> Result<()> {
        build_kinetic_operator_1d(
            &self.gpu.grid.x.mom,
            operator,
            step,
            self.comps.c1.mass_inv,
            velocity,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )
    }

    pub(crate) fn build_kinetic_operator_complex_gpu(
        &self,
        operator: &mut CudaSlice<double2>,
        step: f64,
        velocity: f64,
    ) -> Result<()> {
        build_kinetic_operator_complex_1d(
            &self.gpu.grid.x.mom,
            operator,
            step,
            self.comps.c1.mass_inv,
            velocity,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator_complex,
        )
    }

    pub(crate) fn apply_gp_operator_gpu(
        &mut self,
        time: f64,
        velocity: f64,
    ) -> Result<()> {
        let gp_potential =
            self.gpu.kernels.operators.gp_potential.as_ref().unwrap();

        fft_z2z_into(
            &self.gpu.comps.c1.psi,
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
                .arg(&self.comps.c1.mass_inv)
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
                .arg(&mut self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.pos)
                .arg(&time)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
