use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaView, PushKernelArg};

use crate::condensate::gpu::GpuSystem2D1C;
use crate::error::{Result, SupergrossError};
use crate::numerics::{
    ResidualWorkspaceGpu, compute_residual_gpu, fft_z2z_in_place, fft_z2z_into,
};

impl GpuSystem2D1C {
    pub(crate) fn apply_gpe_operator_into(
        &mut self,
        unweighted_norm: &CudaView<'_, f64>,
        time: f64,
        mass_inv: f64,
        n_inv: f64,
        target_unweighted_norm: f64,
        ny_pow: u32,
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
                .launch_builder(&self.kernels.apply_kinetic_operator)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.mom)
                .arg(&self.grid.y.mom)
                .arg(&mass_inv)
                .arg(&n_inv)
                .arg(&ny_pow)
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
                .launch_builder(self.kernels.gpe_potential.as_ref().unwrap())
                .arg(&self.comps.c1.psi)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.pos)
                .arg(&self.grid.y.pos)
                .arg(&time)
                .arg(unweighted_norm)
                .arg(&target_unweighted_norm)
                .arg(&ny_pow)
                .launch(self.state.launch_config)?;
        }

        Ok(())
    }
}

impl GpuSystem2D1C {
    pub(crate) fn residual_to_cpu(
        &mut self,
        unweighted_norm: &CudaView<'_, f64>,
        time: f64,
        mass_inv: f64,
        n_inv: f64,
        target_unweighted_norm: f64,
        ny_pow: u32,
        residual_workspace_gpu: &mut ResidualWorkspaceGpu,
    ) -> Result<f64> {
        self.apply_gpe_operator_into(
            unweighted_norm,
            time,
            mass_inv,
            n_inv,
            target_unweighted_norm,
            ny_pow,
        )?;

        compute_residual_gpu(
            &self.comps.c1.psi,
            &mut self.comps.workspace,
            unweighted_norm,
            residual_workspace_gpu,
            &self.state,
        )?;

        let mut residual = [0.0_f64];
        self.state.stream.memcpy_dtoh(
            &residual_workspace_gpu.residual(),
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
