use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::components::ComponentId;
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
