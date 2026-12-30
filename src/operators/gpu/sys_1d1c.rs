use super::{build_kinetic_operator_1d, build_kinetic_operator_complex_1d};

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{fft_into_gpu, ifft_inplace_gpu};
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        op: &mut CudaSlice<f64>,
        step: f64,
        velocity: f64,
    ) -> Result<()> {
        build_kinetic_operator_1d(
            &self.gpu.grid.x.mom,
            op,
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
        op: &mut CudaSlice<double2>,
        step: f64,
        velocity: f64,
    ) -> Result<()> {
        build_kinetic_operator_complex_1d(
            &self.gpu.grid.x.mom,
            op,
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

        fft_into_gpu(
            &self.gpu.comps.c1.psi,
            &mut self.workspace.gpu1,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(
                    &self.gpu.kernels.operators.apply_kinetic_operator,
                )
                .arg(&mut self.workspace.gpu1)
                .arg(&self.gpu.grid.x.mom)
                .arg(&self.comps.c1.mass_inv)
                .arg(&velocity)
                .arg(&self.grid.grid_size_inv)
                .launch(self.gpu.state.launch_config)?;
        }

        ifft_inplace_gpu(
            &mut self.workspace.gpu1,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(gp_potential)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&mut self.workspace.gpu1)
                .arg(&self.gpu.grid.x.pos)
                .arg(&time)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
