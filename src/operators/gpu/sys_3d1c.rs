use super::build_kinetic_operator_3d;

use cudarc::cufft::FftDirection;
use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::condensate::Condensate;
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System3D1C;

impl SystemGpu<System3D1C> {
    pub(crate) fn apply_gp_operator(
        &mut self,
        time: f64,
        mass_inv: f64,
        grid_size_inv: f64,
        size_y_pow: u32,
        size_z_pow: u32,
        phi: Option<&CudaSlice<double2>>,
    ) -> Result<()> {
        let gp_potential =
            self.kernels.operators.gp_potential.as_ref().unwrap();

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
                .launch_builder(&self.kernels.operators.apply_kinetic_operator)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.mom)
                .arg(&self.grid.y.mom)
                .arg(&self.grid.z.mom)
                .arg(&mass_inv)
                .arg(&grid_size_inv)
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(self.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.comps.workspace,
            &self.state.stream,
            &self.grid.fft,
            FftDirection::Inverse,
        )?;

        unsafe {
            let mut launch = self.state.stream.launch_builder(gp_potential);
            launch
                .arg(&self.comps.c1.psi)
                .arg(&mut self.comps.workspace);
            if let Some(phi) = phi {
                launch.arg(phi);
            }
            launch
                .arg(&self.grid.x.pos)
                .arg(&self.grid.y.pos)
                .arg(&self.grid.z.pos)
                .arg(&time)
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(self.state.launch_config)?;
        }

        Ok(())
    }
}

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
}
