use ndarray::Zip;
use ndarray::parallel::prelude::*;

use super::super::Observables1D1C;
use super::helpers::{ComponentPositionEnergy, compute_residual_cpu};
use super::one_dimension::{self, MomentumQuantities, PositionMoments};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{MIN_PAR_LEN, component_norm_sqr_cpu, integrate_map};
use crate::system::System1D1C;

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component_energy: ComponentPositionEnergy,
    interaction_energy: f64,
    moments: PositionMoments,
}

impl Condensate<System1D1C> {
    pub(crate) fn observables_cpu(
        &mut self,
        time: f64,
    ) -> Result<Observables1D1C> {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral;
        let total_energy = kinetic_energy
            + position.component_energy.trap
            + position.interaction_energy;
        let velocity = self.frame.as_ref().map(|frame| (frame.velocity)(time));
        let translation = velocity.map(|v| v * momentum.momentum_integral);
        let total_energy_moving = translation.map(|shift| total_energy - shift);
        let chemical_potential_integral = kinetic_energy
            + position.component_energy.trap
            + position.component_energy.interaction_potential;
        let chemical_potential_constraint =
            self.ground_state_effective_velocity().map(|v| {
                (chemical_potential_integral - v * momentum.momentum_integral)
                    / position.moments.norm_sqr
            });
        let residual = self.residual_cpu(time, velocity.unwrap_or(0.0))?;
        let residual_constraint = self.residual_constraint_cpu(time)?;

        Ok(Observables1D1C {
            kinetic_energy,
            trap_energy: position.component_energy.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_moving,
            chemical_potential: (chemical_potential_integral
                - translation.unwrap_or(0.0))
                / position.moments.norm_sqr,
            chemical_potential_constraint,
            position: position.moments.x / position.moments.norm_sqr,
            position_sqr: position.moments.x_sqr / position.moments.norm_sqr,
            momentum: momentum.momentum_integral / momentum.norm_sqr,
            momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
            norm_sqr: position.moments.norm_sqr,
            residual,
            residual_constraint,
        })
    }

    pub(crate) fn kinetic_energy_cpu(&mut self) -> f64 {
        0.5 * self.comps.c1.mass_inv
            * self.momentum_quantities().momentum_sqr_integral
    }

    pub(crate) fn trap_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |i, psi_i| {
            (self.comps.c1.v_ext)(self.grid.x.pos[i], time) * psi_i.norm_sqr()
        })
    }

    pub(crate) fn interaction_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |_, psi_i| {
            (self.comps.e_int)(psi_i.norm_sqr(), time)
        })
    }

    pub(crate) fn total_energy_cpu(&mut self, time: f64) -> f64 {
        self.compute_total_energy_cpu(time, None)
    }

    pub(crate) fn total_energy_moving_cpu(&mut self, time: f64) -> Option<f64> {
        let velocity = (self.frame.as_ref()?.velocity)(time);
        Some(self.compute_total_energy_cpu(time, Some(velocity)))
    }

    fn compute_total_energy_cpu(
        &mut self,
        time: f64,
        velocity: Option<f64>,
    ) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
            + position.component_energy.trap
            + position.interaction_energy
            - velocity.map_or(0.0, |v| v * momentum.momentum_integral)
    }

    pub(crate) fn chemical_potential_cpu(&mut self, time: f64) -> f64 {
        let velocity = self.frame.as_ref().map(|frame| (frame.velocity)(time));
        self.compute_chemical_potential_cpu(time, velocity)
    }

    pub(crate) fn chemical_potential_constraint_cpu(
        &mut self,
        time: f64,
    ) -> Option<f64> {
        self.ground_state_effective_velocity().map(|velocity| {
            self.compute_chemical_potential_cpu(time, Some(velocity))
        })
    }

    fn compute_chemical_potential_cpu(
        &mut self,
        time: f64,
        velocity: Option<f64>,
    ) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        (0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
            + position.component_energy.trap
            + position.component_energy.interaction_potential
            - velocity.map_or(0.0, |v| v * momentum.momentum_integral))
            / position.moments.norm_sqr
    }

    pub(crate) fn position_cpu(&self) -> f64 {
        let moments =
            one_dimension::position_moments(&self.comps.c1.psi, &self.grid);
        moments.x / moments.norm_sqr
    }

    pub(crate) fn position_sqr_cpu(&self) -> f64 {
        let moments =
            one_dimension::position_moments(&self.comps.c1.psi, &self.grid);
        moments.x_sqr / moments.norm_sqr
    }

    pub(crate) fn momentum_cpu(&mut self) -> f64 {
        let quantities = self.momentum_quantities();
        quantities.momentum_integral / quantities.norm_sqr
    }

    pub(crate) fn momentum_sqr_cpu(&mut self) -> f64 {
        let quantities = self.momentum_quantities();
        quantities.momentum_sqr_integral / quantities.norm_sqr
    }

    pub(crate) fn norm_sqr_cpu(&self) -> f64 {
        component_norm_sqr_cpu(&self.comps.c1.psi, self.grid.x.spacing)
    }

    pub(crate) fn residual_cpu(
        &mut self,
        time: f64,
        velocity: f64,
    ) -> Result<f64> {
        self.apply_gp_operator_cpu(time, velocity);
        let h_psi = &mut self.workspace.cpu1;
        compute_residual_cpu(&self.comps.c1.psi, h_psi, self.grid.x.spacing)
    }

    pub(crate) fn residual_constraint_cpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_velocity()
            .map(|velocity| self.residual_cpu(time, velocity))
            .transpose()
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::from(&self.comps.c1.psi)
            .and(&self.grid.x.pos)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .fold(
                PositionQuantities::default,
                |mut quantities, (psi_i, &x)| {
                    let density = psi_i.norm_sqr();
                    let trap_potential = (self.comps.c1.v_ext)(x, time);
                    let interaction_energy_density =
                        (self.comps.e_int)(density, time);
                    let interaction_potential =
                        (self.comps.c1.v_int)(density, time);

                    quantities.component_energy.add(
                        trap_potential,
                        interaction_potential,
                        density,
                    );
                    quantities.interaction_energy += interaction_energy_density;
                    quantities.moments.add(x, density);

                    quantities
                },
            )
            .reduce(PositionQuantities::default, |mut left, right| {
                left.component_energy.merge(right.component_energy);
                left.interaction_energy += right.interaction_energy;
                left.moments.merge(right.moments);

                left
            });

        quantities.component_energy.scale(self.grid.x.spacing);
        quantities.interaction_energy *= self.grid.x.spacing;
        quantities.moments.scale(self.grid.x.spacing);

        quantities
    }

    fn momentum_quantities(&mut self) -> MomentumQuantities {
        let psi_p = &mut self.workspace.cpu1;
        one_dimension::momentum_quantities(
            &self.comps.c1.psi,
            psi_p,
            &self.grid,
        )
    }
}
