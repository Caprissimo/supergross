use super::build_kinetic_operator_3d;

use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        operator: (
            &mut CudaSlice<f64>,
            &mut CudaSlice<f64>,
            &mut CudaSlice<f64>,
        ),
        step: f64,
    ) -> Result<()> {
        build_kinetic_operator_3d(
            (
                &self.gpu.grid.x.mom,
                &self.gpu.grid.y.mom,
                &self.gpu.grid.z.mom,
            ),
            operator,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )
    }

    pub(crate) fn apply_gp_operator_gpu(&mut self, time: f64) -> Result<()> {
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
                .arg(&self.gpu.grid.y.mom)
                .arg(&self.gpu.grid.z.mom)
                .arg(&self.comps.c1.mass_inv)
                .arg(&self.grid.grid_size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.workspace,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Inverse,
        )?;

        unsafe {
            let mut launch = self.gpu.state.stream.launch_builder(gp_potential);
            launch
                .arg(&self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.workspace);
            if let Some(dipolar) = &self.dipolar_interaction {
                launch.arg(&dipolar.workspace_gpu);
            }
            launch
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&self.gpu.grid.z.pos)
                .arg(&time)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
