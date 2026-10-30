use super::build_kinetic_operator_3d;

use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaSlice, PushKernelArg};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::condensate::gpu::SystemGpu;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, fft_z2z_into};
use crate::system::System3D2C;

impl SystemGpu<System3D2C> {
    pub(crate) fn apply_gp_operator(
        &mut self,
        component: ComponentId,
        time: f64,
        mass_inv: f64,
        grid_size_inv: f64,
        size_y_pow: u32,
        size_z_pow: u32,
    ) -> Result<()> {
        self.ensure_gp_potential()?;

        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        let first = component == ComponentId::First;

        fft_z2z_into(
            &selected.psi,
            &mut self.comps.workspace,
            &self.state.stream,
            &self.grid.fft,
            FftDirection::Forward,
        )?;

        unsafe {
            self.state
                .stream
                .launch_builder(&self.state.kernels.apply_kinetic_operator)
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
            self.state
                .stream
                .launch_builder(
                    self.state.kernels.gp_potential.as_ref().unwrap(),
                )
                .arg(&self.comps.c1.psi)
                .arg(&self.comps.c2.psi)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.pos)
                .arg(&self.grid.y.pos)
                .arg(&self.grid.z.pos)
                .arg(&time)
                .arg(&first)
                .arg(&size_y_pow)
                .arg(&size_z_pow)
                .launch(self.state.launch_config)?;
        }

        Ok(())
    }
}

impl Condensate<System3D2C> {
    pub(crate) fn build_kinetic_operator_gpu(
        &self,
        operator_c1: (
            &mut CudaSlice<f64>,
            &mut CudaSlice<f64>,
            &mut CudaSlice<f64>,
        ),
        operator_c2: (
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
            operator_c1,
            step,
            self.comps.c1.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.general.build_kinetic_operator,
        )?;

        build_kinetic_operator_3d(
            (
                &self.gpu.grid.x.mom,
                &self.gpu.grid.y.mom,
                &self.gpu.grid.z.mom,
            ),
            operator_c2,
            step,
            self.comps.c2.mass_inv,
            self.grid.grid_size_inv,
            &self.gpu.state.stream,
            &self.gpu.state.kernels.general.build_kinetic_operator,
        )
    }
}
