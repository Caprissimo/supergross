use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::components::ComponentId;
use crate::condensate::gpu::SystemGpu;
use crate::error::{Result, SupergrossError};
use crate::numerics::{compute_residual_gpu, fft_z2z_in_place, fft_z2z_into};
use crate::system::System1D2C;

impl SystemGpu<System1D2C> {
    pub(crate) fn apply_gpe_operator_into(
        &mut self,
        component: ComponentId,
        time: f64,
        mass_inv: f64,
        n_inv: f64,
        target_unweighted_norm: (f64, f64),
    ) -> Result<()> {
        self.ensure_gpe_potential()?;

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
                .arg(&mass_inv)
                .arg(&n_inv)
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
                .arg(&self.comps.c2.psi)
                .arg(&mut self.comps.workspace)
                .arg(&self.grid.x.pos)
                .arg(&time)
                .arg(&self.comps.c1.unweighted_norm)
                .arg(&self.comps.c2.unweighted_norm)
                .arg(&target_unweighted_norm.0)
                .arg(&target_unweighted_norm.1)
                .arg(&first)
                .launch(self.state.launch_config)?;
        }

        Ok(())
    }
}

impl SystemGpu<System1D2C> {
    pub(crate) fn residual_to_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        mass_inv: f64,
        n_inv: f64,
        target_unweighted_norm: (f64, f64),
    ) -> Result<f64> {
        self.apply_gpe_operator_into(
            component,
            time,
            mass_inv,
            n_inv,
            target_unweighted_norm,
        )?;

        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        compute_residual_gpu(
            &selected.psi,
            &mut self.comps.workspace,
            &selected.unweighted_norm.slice(..),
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
