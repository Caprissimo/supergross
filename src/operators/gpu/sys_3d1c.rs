use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::condensate::gpu::SystemGpu;
use crate::error::{Result, SupergrossError};
use crate::numerics::{compute_residual_gpu, fft_z2z_in_place, fft_z2z_into};
use crate::system::System3D1C;

impl SystemGpu<System3D1C> {
    pub(crate) fn apply_gpe_operator_into(
        &mut self,
        time: f64,
        mass_inv: f64,
        n_inv: f64,
        target_unweighted_norm: f64,
        ny_pow: u32,
        nz_pow: u32,
    ) -> Result<()> {
        self.ensure_gpe_potential()?;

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
                .launch_builder(&self.state.kernels.apply_kinetic_operator)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.mom)
                .arg(&self.grid.y.mom)
                .arg(&self.grid.z.mom)
                .arg(&mass_inv)
                .arg(&n_inv)
                .arg(&ny_pow)
                .arg(&nz_pow)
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
                    self.state.kernels.gpe_potential.as_ref().unwrap(),
                )
                .arg(&self.comps.c1.psi)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.pos)
                .arg(&self.grid.y.pos)
                .arg(&self.grid.z.pos)
                .arg(&time)
                .arg(&self.comps.c1.unweighted_norm)
                .arg(&target_unweighted_norm)
                .arg(&ny_pow)
                .arg(&nz_pow)
                .launch(self.state.launch_config)?;
        }

        Ok(())
    }
}

impl SystemGpu<System3D1C> {
    pub(crate) fn residual_to_cpu(
        &mut self,
        time: f64,
        mass_inv: f64,
        n_inv: f64,
        target_unweighted_norm: f64,
        ny_pow: u32,
        nz_pow: u32,
    ) -> Result<f64> {
        self.apply_gpe_operator_into(
            time,
            mass_inv,
            n_inv,
            target_unweighted_norm,
            ny_pow,
            nz_pow,
        )?;

        compute_residual_gpu(
            &self.comps.c1.psi,
            &mut self.comps.workspace,
            &self.comps.c1.unweighted_norm.slice(..),
            &mut self.state,
        )?;

        let mut residual = [0.0_f64];
        self.state.stream.memcpy_dtoh(
            &self.state.residual_quantities.residual(),
            &mut residual[..],
        )?;

        if !residual[0].is_finite() {
            return Err(SupergrossError::ResidualComputationFailed {
                reason: "computed residual is not finite",
            });
        }

        Ok(residual[0])
    }
}
