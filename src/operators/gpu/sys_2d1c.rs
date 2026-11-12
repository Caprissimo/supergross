use super::build_kinetic_operator_2d;

use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::frame::Frame2D1C;
use crate::grid::Grid2D;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System2D1C;

impl SystemGpu<System2D1C> {
    pub(crate) fn apply_gp_operator(
        &mut self,
        time: f64,
        mass_inv: f64,
        grid: &Grid2D,
        frame: Option<&Frame2D1C>,
    ) -> Result<()> {
        let gp_potential =
            self.kernels.operators.gp_potential.as_ref().unwrap();

        if let Some(frame) = frame {
            let omega = (frame.omega)(time);
            let rotation = self.kernels.rotation.as_ref().unwrap();

            fft_z2z_into(
                &mut self.comps.c1.psi,
                &mut self.comps.workspace,
                &self.state.stream,
                &self.grid.fft_x,
                FftDirection::Forward,
            )?;

            unsafe {
                self.state
                    .stream
                    .launch_builder(&rotation.apply_rotating_operator_x)
                    .arg(&mut self.comps.workspace)
                    .arg(&self.grid.x.mom)
                    .arg(&self.grid.y.pos)
                    .arg(&omega)
                    .arg(&mass_inv)
                    .arg(&grid.x.size_inv)
                    .arg(&grid.y.size_pow)
                    .launch(self.state.launch_config)?;
            }

            fft_z2z_in_place(
                &mut self.comps.workspace,
                &self.state.stream,
                &self.grid.fft_x,
                FftDirection::Inverse,
            )?;
            fft_z2z_in_place(
                &mut self.comps.workspace,
                &self.state.stream,
                &self.grid.fft_y,
                FftDirection::Forward,
            )?;
            fft_z2z_in_place(
                &mut self.comps.c1.psi,
                &self.state.stream,
                &self.grid.fft_y,
                FftDirection::Forward,
            )?;

            unsafe {
                self.state
                    .stream
                    .launch_builder(&rotation.add_rotating_operator_y)
                    .arg(&mut self.comps.c1.psi)
                    .arg(&mut self.comps.workspace)
                    .arg(&self.grid.x.pos)
                    .arg(&self.grid.y.mom)
                    .arg(&omega)
                    .arg(&mass_inv)
                    .arg(&grid.y.size_inv)
                    .arg(&grid.y.size_pow)
                    .launch(self.state.launch_config)?;
            }

            fft_z2z_in_place(
                &mut self.comps.workspace,
                &self.state.stream,
                &self.grid.fft_y,
                FftDirection::Inverse,
            )?;
            fft_z2z_in_place(
                &mut self.comps.c1.psi,
                &self.state.stream,
                &self.grid.fft_y,
                FftDirection::Inverse,
            )?;
        } else {
            fft_z2z_into(
                &self.comps.c1.psi,
                &mut self.comps.workspace,
                &self.state.stream,
                &self.grid.fft,
                FftDirection::Forward,
            )?;

            unsafe {
                self.state
                    .stream
                    .launch_builder(
                        &self.kernels.operators.apply_kinetic_operator,
                    )
                    .arg(&mut self.comps.workspace)
                    .arg(&self.grid.x.mom)
                    .arg(&self.grid.y.mom)
                    .arg(&mass_inv)
                    .arg(&grid.grid_size_inv)
                    .arg(&grid.y.size_pow)
                    .launch(self.state.launch_config)?;
            }

            fft_z2z_in_place(
                &mut self.comps.workspace,
                &self.state.stream,
                &self.grid.fft,
                FftDirection::Inverse,
            )?;
        }

        unsafe {
            self.state
                .stream
                .launch_builder(gp_potential)
                .arg(&self.comps.c1.psi)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.pos)
                .arg(&self.grid.y.pos)
                .arg(&time)
                .arg(&grid.y.size_pow)
                .launch(self.state.launch_config)?;
        }

        Ok(())
    }
}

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
}
