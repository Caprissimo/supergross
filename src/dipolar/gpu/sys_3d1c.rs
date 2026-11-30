use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{fft_z2z_in_place, normalize_vector3};
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn update_dipolar_potential_gpu(
        &mut self,
        time: f64,
    ) -> Result<()> {
        let Some(dipolar) = &self.dipolar_interaction else {
            return Ok(());
        };

        let strength = (dipolar.strength)(time);
        let (ex, ey, ez) =
            normalize_vector3("direction", (dipolar.direction)(time))?;
        let kernels = self.gpu.kernels.dipolar.as_ref().unwrap();

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.density_into_complex)
                .arg(&mut self.gpu.comps.workspace_2)
                .arg(&self.gpu.comps.c1.psi)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.workspace_2,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Forward,
        )?;

        unsafe {
            self.gpu
                .state
                .stream
                .launch_builder(&kernels.apply_dipolar_kernel)
                .arg(&mut self.gpu.comps.workspace_2)
                .arg(&self.gpu.grid.x.mom)
                .arg(&self.gpu.grid.y.mom)
                .arg(&self.gpu.grid.z.mom)
                .arg(&strength)
                .arg(&ex)
                .arg(&ey)
                .arg(&ez)
                .arg(&dipolar.cutoff_radius)
                .arg(&self.grid.grid_size_inv)
                .arg(&self.grid.y.size_pow)
                .arg(&self.grid.z.size_pow)
                .launch(self.gpu.state.launch_config)?;
        }

        fft_z2z_in_place(
            &mut self.gpu.comps.workspace_2,
            &self.gpu.state.stream,
            &self.gpu.grid.fft,
            FftDirection::Inverse,
        )?;

        Ok(())
    }
}
