use cudarc::cufft::FftDirection;
use cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};

use crate::condensate::gpu::GpuSystem1D1C;
use crate::error::{Result, SupergrossError};
use crate::numerics::{
    ResidualWorkspaceGpu, compute_residual_gpu, fft_z2z_in_place, fft_z2z_into,
};

impl GpuSystem1D1C {
    pub(crate) fn apply_gpe_operator_into(
        &mut self,
        unweighted_norm: &CudaView<'_, f64>,
        time: f64,
    ) -> Result<()> {
        self.ensure_gpe_potential()?;

        let n_inv = 1.0 / self.grid.x.n as f64;

        let target_unweighted_norm =
            (self.comps.c1.normalization / self.grid.x.spacing).sqrt();

        let threads = 256u32.min(self.grid.x.n as u32);
        let blocks = (self.grid.x.n as u32 + threads - 1) / threads;
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };

        fft_z2z_into(
            &self.comps.c1.psi,
            &mut self.comps.workspace,
            &self.exec.stream,
            &self.grid.x.fft,
            FftDirection::Forward,
        )?;

        unsafe {
            self.exec
                .stream
                .launch_builder(&self.kernels.apply_kinetic_operator)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.mom)
                .arg(&self.comps.c1.mass_inv)
                .arg(&n_inv)
                .launch(config)?;
        }

        fft_z2z_in_place(
            &mut self.comps.workspace,
            &self.exec.stream,
            &self.grid.x.fft,
            FftDirection::Inverse,
        )?;

        unsafe {
            self.exec
                .stream
                .launch_builder(self.kernels.gpe_potential.as_ref().unwrap())
                .arg(&self.comps.c1.psi)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.pos)
                .arg(&time)
                .arg(unweighted_norm)
                .arg(&target_unweighted_norm)
                .launch(config)?;
        }

        Ok(())
    }
}

impl GpuSystem1D1C {
    pub(crate) fn residual_to_cpu(
        &mut self,
        unweighted_norm: &CudaView<'_, f64>,
        time: f64,
        residual_workspace_gpu: &mut ResidualWorkspaceGpu,
    ) -> Result<f64> {
        self.apply_gpe_operator_into(unweighted_norm, time)?;

        compute_residual_gpu(
            &self.comps.c1.psi,
            &mut self.comps.workspace,
            unweighted_norm,
            residual_workspace_gpu,
            &self.exec,
        )?;

        let mut residual = [0.0_f64];
        self.exec.stream.memcpy_dtoh(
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
