use super::build_kinetic_operator_2d;

use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        operator: (&mut CudaSlice<f64>, &mut CudaSlice<f64>),
        step: f64,
    ) -> Result<()> {
        build_kinetic_operator_2d(
            (&self.gpu.grid.x.mom, &self.gpu.grid.y.mom),
            operator,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.kernels.general.build_kinetic_operator,
        )
    }

    pub(crate) fn apply_gp_operator_gpu(&mut self, time: f64) -> Result<()> {
        let omega = self
            .frame
            .as_ref()
            .map(|frame| (frame.omega)(time))
            .or_else(|| self.ground_state_effective_omega());
        let gp_potential =
            self.gpu.kernels.operators.gp_potential.as_ref().unwrap();

        if let Some(omega) = omega {
            let rotation = self.gpu.kernels.rotation.as_ref().unwrap();

            fft_z2z_into(
                &mut self.gpu.comps.c1.psi,
                &mut self.gpu.comps.workspace,
                &self.gpu.state.stream,
                &self.gpu.grid.fft_x,
                FftDirection::Forward,
            )?;

            unsafe {
                self.gpu
                    .state
                    .stream
                    .launch_builder(&rotation.apply_rotating_operator_x)
                    .arg(&mut self.gpu.comps.workspace)
                    .arg(&self.gpu.grid.x.mom)
                    .arg(&self.gpu.grid.y.pos)
                    .arg(&omega)
                    .arg(&self.comps.c1.mass_inv)
                    .arg(&self.grid.x.size_inv)
                    .arg(&self.grid.y.size_pow)
                    .launch(self.gpu.state.launch_config)?;
            }

            fft_z2z_in_place(
                &mut self.gpu.comps.workspace,
                &self.gpu.state.stream,
                &self.gpu.grid.fft_x,
                FftDirection::Inverse,
            )?;
            fft_z2z_in_place(
                &mut self.gpu.comps.workspace,
                &self.gpu.state.stream,
                &self.gpu.grid.fft_y,
                FftDirection::Forward,
            )?;
            fft_z2z_in_place(
                &mut self.gpu.comps.c1.psi,
                &self.gpu.state.stream,
                &self.gpu.grid.fft_y,
                FftDirection::Forward,
            )?;

            unsafe {
                self.gpu
                    .state
                    .stream
                    .launch_builder(&rotation.add_rotating_operator_y)
                    .arg(&mut self.gpu.comps.c1.psi)
                    .arg(&mut self.gpu.comps.workspace)
                    .arg(&self.gpu.grid.x.pos)
                    .arg(&self.gpu.grid.y.mom)
                    .arg(&omega)
                    .arg(&self.comps.c1.mass_inv)
                    .arg(&self.grid.y.size_inv)
                    .arg(&self.grid.y.size_pow)
                    .launch(self.gpu.state.launch_config)?;
            }

            fft_z2z_in_place(
                &mut self.gpu.comps.workspace,
                &self.gpu.state.stream,
                &self.gpu.grid.fft_y,
                FftDirection::Inverse,
            )?;
            fft_z2z_in_place(
                &mut self.gpu.comps.c1.psi,
                &self.gpu.state.stream,
                &self.gpu.grid.fft_y,
                FftDirection::Inverse,
            )?;
        } else {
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
                    .arg(&self.comps.c1.mass_inv)
                    .arg(&self.grid.grid_size_inv)
                    .arg(&self.grid.y.size_pow)
                    .launch(self.gpu.state.launch_config)?;
            }

            fft_z2z_in_place(
                &mut self.gpu.comps.workspace,
                &self.gpu.state.stream,
                &self.gpu.grid.fft,
                FftDirection::Inverse,
            )?;
        }

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(gp_potential)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&mut self.gpu.comps.workspace)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&time)
                .arg(&self.grid.y.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        Ok(())
    }
}
