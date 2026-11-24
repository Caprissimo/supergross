use cudarc::driver::PushKernelArg;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

use super::super::Observables1D1C;
use super::helpers::compute_residual_gpu;
use super::one_dimension::{self, MomentumQuantities};

pub(crate) const POSITION_QUANTITIES_COUNT: usize = 6;
pub(crate) const MOMENTUM_QUANTITIES_COUNT: usize = 3;

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    norm_sqr: f64,
    trap: f64,
    interaction_energy: f64,
    interaction_potential: f64,
    x: f64,
    x_sqr: f64,
}

impl Condensate<System1D1C> {
    pub(crate) fn observables_gpu(
        &mut self,
        time: f64,
    ) -> Result<Observables1D1C> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral;
        let total_energy =
            kinetic_energy + position.trap + position.interaction_energy;
        let velocity = self.frame.as_ref().map(|frame| (frame.velocity)(time));
        let translation = velocity.map(|v| v * momentum.momentum_integral);
        let total_energy_moving = translation.map(|shift| total_energy - shift);
        let chemical_potential_integral =
            kinetic_energy + position.trap + position.interaction_potential;
        let chemical_potential_constraint =
            self.ground_state_effective_velocity().map(|v| {
                (chemical_potential_integral - v * momentum.momentum_integral)
                    / position.norm_sqr
            });
        let residual = self.residual_gpu(time, velocity.unwrap_or(0.0))?;
        let residual_constraint = self.residual_constraint_gpu(time)?;

        Ok(Observables1D1C {
            kinetic_energy,
            trap_energy: position.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_moving,
            chemical_potential: (chemical_potential_integral
                - translation.unwrap_or(0.0))
                / position.norm_sqr,
            chemical_potential_constraint,
            position: position.x / position.norm_sqr,
            position_sqr: position.x_sqr / position.norm_sqr,
            momentum: momentum.momentum_integral / momentum.norm_sqr,
            momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
            norm_sqr: position.norm_sqr,
            residual,
            residual_constraint,
        })
    }

    pub(crate) fn kinetic_energy_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok(0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral)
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
        self.compute_total_energy_gpu(time, None)
    }

    pub(crate) fn total_energy_moving_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        let Some(frame) = &self.frame else {
            return Ok(None);
        };
        let velocity = (frame.velocity)(time);
        Ok(Some(self.compute_total_energy_gpu(time, Some(velocity))?))
    }

    fn compute_total_energy_gpu(
        &mut self,
        time: f64,
        velocity: Option<f64>,
    ) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        Ok(
            0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
                + position.trap
                + position.interaction_energy
                - velocity.map_or(0.0, |v| v * momentum.momentum_integral),
        )
    }

    pub(crate) fn chemical_potential_gpu(&mut self, time: f64) -> Result<f64> {
        let velocity = self.frame.as_ref().map(|frame| (frame.velocity)(time));
        self.compute_chemical_potential_gpu(time, velocity)
    }

    pub(crate) fn chemical_potential_constraint_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_velocity()
            .map(|velocity| {
                self.compute_chemical_potential_gpu(time, Some(velocity))
            })
            .transpose()
    }

    fn compute_chemical_potential_gpu(
        &mut self,
        time: f64,
        velocity: Option<f64>,
    ) -> Result<f64> {
        let position = self.position_quantities_gpu(time)?;
        let momentum = self.momentum_quantities_gpu()?;
        Ok(
            (0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
                + position.trap
                + position.interaction_potential
                - velocity.map_or(0.0, |v| v * momentum.momentum_integral))
                / position.norm_sqr,
        )
    }

    pub(crate) fn position_gpu(&mut self) -> Result<f64> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok(position.x / position.norm_sqr)
    }

    pub(crate) fn position_sqr_gpu(&mut self) -> Result<f64> {
        let position = self.position_quantities_gpu(0.0)?;
        Ok(position.x_sqr / position.norm_sqr)
    }

    pub(crate) fn momentum_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok(momentum.momentum_integral / momentum.norm_sqr)
    }

    pub(crate) fn momentum_sqr_gpu(&mut self) -> Result<f64> {
        let momentum = self.momentum_quantities_gpu()?;
        Ok(momentum.momentum_sqr_integral / momentum.norm_sqr)
    }

    pub(crate) fn norm_sqr_gpu(&mut self) -> Result<f64> {
        Ok(self.position_quantities_gpu(0.0)?.norm_sqr)
    }

    pub(crate) fn residual_gpu(
        &mut self,
        time: f64,
        velocity: f64,
    ) -> Result<f64> {
        self.ensure_gp_potential_kernels()?;
        self.apply_gp_operator_gpu(time, velocity)?;

        compute_residual_gpu(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            self.comps.c1.target_unweighted_norm,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
        )
    }

    pub(crate) fn residual_constraint_gpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_velocity()
            .map(|velocity| self.residual_gpu(time, velocity))
            .transpose()
    }

    fn position_quantities_gpu(
        &mut self,
        time: f64,
    ) -> Result<PositionQuantities> {
        self.ensure_position_quantities_kernel()?;
        let position_quantities =
            self.gpu.kernels.position_quantities.as_ref().unwrap();
        let reduce_sums = &self.gpu.kernels.general.reduce_sums;
        let grid_size = self.grid.grid_size as u32;
        let stream = &self.gpu.state.stream;
        let workspace = &mut self.gpu.state.reduction_workspace;
        let config = workspace.launch_config;
        unsafe {
            let mut partials =
                workspace.partials_mut(POSITION_QUANTITIES_COUNT);
            stream
                .launch_builder(position_quantities)
                .arg(&self.gpu.comps.c1.psi)
                .arg(&self.gpu.grid.x.pos)
                .arg(&mut partials)
                .arg(&grid_size)
                .arg(&time)
                .launch(config)?;
        }

        let quantities = workspace.reduce::<POSITION_QUANTITIES_COUNT>(
            reduce_sums,
            self.grid.x.spacing,
            stream,
        )?;
        let [
            norm_sqr,
            trap,
            interaction_energy,
            interaction_potential,
            x,
            x_sqr,
        ] = quantities;
        Ok(PositionQuantities {
            norm_sqr,
            trap,
            interaction_energy,
            interaction_potential,
            x,
            x_sqr,
        })
    }

    fn momentum_quantities_gpu(&mut self) -> Result<MomentumQuantities> {
        one_dimension::momentum_quantities(
            &self.gpu.comps.c1.psi,
            &mut self.gpu.comps.workspace,
            &self.grid,
            &self.gpu.grid,
            &mut self.gpu.state,
            &self.gpu.kernels.general,
            &self.gpu.kernels.momentum_quantities,
        )
    }
}
