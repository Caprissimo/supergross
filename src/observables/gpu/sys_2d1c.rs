use cudarc::cufft::FftDirection;
use cudarc::driver::PushKernelArg;

use crate::condensate::Condensate;
use crate::condensate::gpu::SystemSpecGpu;
use crate::error::Result;
use crate::numerics::fft_z2z_into;
use crate::system::System2D1C;

use super::super::Observables2D1C;
use super::helpers::compute_residual_gpu;
use super::two_dimensions::{self, MomentumQuantities};

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    norm_sqr: f64,
    trap: f64,
    interaction_energy: f64,
    interaction_potential: f64,
    x: f64,
    y: f64,
    x_sqr: f64,
    y_sqr: f64,
}

impl Condensate<System2D1C> {
    pub(crate) fn observables_gpu(
        &mut self,
        time: f64,
    ) -> Result<Observables2D1C> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr);
        let total_energy =
            kinetic_energy + position.trap + position.interaction_energy;
        let angular_momentum = self.angular_momentum_gpu()?;
        let rotation = self
            .frame
            .as_ref()
            .map(|frame| (frame.omega)(time) * angular_momentum);
        let chemical_potential =
            (kinetic_energy + position.trap + position.interaction_potential)
                / position.norm_sqr
                - rotation.unwrap_or(0.0);
        let total_energy_rotating = rotation
            .map(|rotation| total_energy - rotation * position.norm_sqr);
        let residual = self.residual_gpu(time)?;

        Ok(Observables2D1C {
            kinetic_energy,
            trap_energy: position.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_rotating,
            chemical_potential,
            angular_momentum,
            position_axes: (
                position.x / position.norm_sqr,
                position.y / position.norm_sqr,
            ),
            position_sqr_axes: (
                position.x_sqr / position.norm_sqr,
                position.y_sqr / position.norm_sqr,
            ),
            position_sqr: (position.x_sqr + position.y_sqr) / position.norm_sqr,
            momentum_axes: (
                momentum.px / momentum.norm_sqr,
                momentum.py / momentum.norm_sqr,
            ),
            momentum_sqr_axes: (
                momentum.px_sqr / momentum.norm_sqr,
                momentum.py_sqr / momentum.norm_sqr,
            ),
            momentum_sqr: (momentum.px_sqr + momentum.py_sqr)
                / momentum.norm_sqr,
            norm_sqr: position.norm_sqr,
            residual,
        })
    }

    pub(crate) fn kinetic_energy_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok(0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr))
    }

    pub(crate) fn trap_energy_gpu(&mut self, time: f64) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.trap)
    }

    pub(crate) fn interaction_energy_gpu(&mut self, time: f64) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.interaction_energy)
    }

    pub(crate) fn interaction_potential_integral_gpu(
        &mut self,
        time: f64,
    ) -> Result<f64> {
        Ok(self.position_quantities_gpu(time)?.interaction_potential)
    }

    pub(crate) fn total_energy_gpu(&mut self, time: f64) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        Ok(
            0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
                + position.trap
                + position.interaction_energy,
        )
    }

    pub(crate) fn total_energy_rotating_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        let Some(frame) = &self.frame else {
            return Ok(None);
        };
        let omega = (frame.omega)(time);
        let total_energy = self.total_energy_gpu(time)?;
        let angular_momentum = self.angular_momentum_gpu()?;
        Ok(Some(
            total_energy - omega * angular_momentum * self.norm_sqr_gpu()?,
        ))
    }

    pub(crate) fn chemical_potential_gpu(&mut self, time: f64) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        let chemical_potential = (0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr)
            + position.trap
            + position.interaction_potential)
            / position.norm_sqr;

        if let Some(frame) = &self.frame {
            let omega = (frame.omega)(time);
            Ok(chemical_potential - omega * self.angular_momentum_gpu()?)
        } else {
            Ok(chemical_potential)
        }
    }

    pub(crate) fn angular_momentum_gpu(&mut self) -> Result<f64> {
        let norm_sqr = self.norm_sqr_gpu()?;
        let psi = &self.gpu.comps.c1.psi;
        let fft_workspace = &mut self.gpu.comps.workspace;
        let grid = &self.grid;
        let grid_gpu = &self.gpu.grid;
        let state = &mut self.gpu.state;
        let kernel = state
            .kernels
            .observables
            .as_ref()
            .unwrap()
            .angular_momentum
            .as_ref()
            .unwrap();
        let reduce_sums = &state.kernels.general.reduce_sums;
        let grid_size = grid.grid_size as u32;
        let stream = &state.stream;
        let workspace = &mut state.reduction_workspace;
        let config = workspace.launch_config;

        let mut angular_momentum = 0.0;
        for (fft, r, p, momentum_x, weight) in [
            (
                &grid_gpu.fft_y,
                &grid_gpu.x.pos,
                &grid_gpu.y.mom,
                false,
                grid.dxdy * grid.y.size_inv,
            ),
            (
                &grid_gpu.fft_x,
                &grid_gpu.y.pos,
                &grid_gpu.x.mom,
                true,
                -grid.dxdy * grid.x.size_inv,
            ),
        ] {
            fft_z2z_into(
                psi,
                fft_workspace,
                stream,
                fft,
                FftDirection::Forward,
            )?;

            unsafe {
                let mut partials = workspace.partials_mut(1);
                stream
                    .launch_builder(kernel)
                    .arg(&*fft_workspace)
                    .arg(r)
                    .arg(p)
                    .arg(&mut partials)
                    .arg(&grid_size)
                    .arg(&grid.y.size_pow)
                    .arg(&momentum_x)
                    .launch(config)?;
            }

            let [contribution] =
                workspace.reduce::<1>(reduce_sums, weight, stream)?;
            angular_momentum += contribution;
        }

        Ok(angular_momentum / norm_sqr)
    }

    pub(crate) fn position_axes_gpu(&mut self) -> Result<(f64, f64)> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok((
            position.x / position.norm_sqr,
            position.y / position.norm_sqr,
        ))
    }

    pub(crate) fn position_sqr_axes_gpu(&mut self) -> Result<(f64, f64)> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok((
            position.x_sqr / position.norm_sqr,
            position.y_sqr / position.norm_sqr,
        ))
    }

    pub(crate) fn position_sqr_gpu(&mut self) -> Result<f64> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok((position.x_sqr + position.y_sqr) / position.norm_sqr)
    }

    pub(crate) fn momentum_axes_gpu(&mut self) -> Result<(f64, f64)> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok((
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
        ))
    }

    pub(crate) fn momentum_sqr_axes_gpu(&mut self) -> Result<(f64, f64)> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok((
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
        ))
    }

    pub(crate) fn momentum_sqr_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok((momentum.px_sqr + momentum.py_sqr) / momentum.norm_sqr)
    }

    pub(crate) fn norm_sqr_gpu(&mut self) -> Result<f64> {
        Ok(self.position_quantities_gpu(0.0)?.norm_sqr)
    }

    pub(crate) fn residual_gpu(&mut self, time: f64) -> Result<f64> {
        self.ensure_gp_potential_kernels()?;
        self.gpu.apply_gp_operator(
            time,
            self.comps.c1.mass_inv,
            &self.grid,
            self.frame.as_ref(),
        )?;

        compute_residual_gpu(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
        )
    }

    fn position_quantities_gpu(
        &mut self,
        time: f64,
    ) -> Result<PositionQuantities> {
        let position_quantities = &self
            .gpu
            .state
            .kernels
            .observables
            .as_ref()
            .unwrap()
            .position_quantities;
        let reduce_sums = &self.gpu.state.kernels.general.reduce_sums;
        let grid_size = self.grid.grid_size as u32;
        let stream = &self.gpu.state.stream;
        let workspace = &mut self.gpu.state.reduction_workspace;
        let config = workspace.launch_config;
        unsafe {
            let mut partials =
                workspace.partials_mut(System2D1C::POSITION_QUANTITIES_COUNT);
            stream
                .launch_builder(position_quantities)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&self.gpu.grid.y.pos)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&self.grid.y.size_pow)
                .arg(&time)
                .launch(config)?;
        }

        let quantities = workspace
            .reduce::<{ System2D1C::POSITION_QUANTITIES_COUNT }>(
                reduce_sums,
                self.grid.dxdy,
                stream,
            )?;
        let [
            norm_sqr,
            trap,
            interaction_energy,
            interaction_potential,
            x,
            y,
            x_sqr,
            y_sqr,
        ] = quantities;
        Ok(PositionQuantities {
            norm_sqr,
            trap,
            interaction_energy,
            interaction_potential,
            x,
            y,
            x_sqr,
            y_sqr,
        })
    }

    fn momentum_quantities_gpu(&mut self) -> Result<MomentumQuantities> {
        two_dimensions::momentum_quantities(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            &self.grid,
            &self.gpu.grid,
            &mut self.gpu.state,
        )
    }
}
