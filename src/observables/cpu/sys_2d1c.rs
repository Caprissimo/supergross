use ndarray::Zip;
use ndarray::parallel::prelude::*;

use super::super::Observables2D1C;
use super::helpers::{ComponentPositionEnergy, compute_residual_cpu};
use super::two_dimensions::{self, MomentumQuantities, PositionMoments};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{MIN_PAR_LEN, component_norm_sqr_cpu, integrate_map};
use crate::system::System2D1C;

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component_energy: ComponentPositionEnergy,
    interaction_energy: f64,
    moments: PositionMoments,
}

impl Condensate<System2D1C> {
    pub(crate) fn observables_cpu(
        &mut self,
        time: f64,
    ) -> Result<Observables2D1C> {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr);
        let total_energy = kinetic_energy
            + position.component_energy.trap
            + position.interaction_energy;
        let angular_momentum =
            self.angular_momentum_with_norm_cpu(position.moments.norm_sqr);
        let rotation = self
            .frame
            .as_ref()
            .map(|frame| (frame.omega)(time) * angular_momentum);
        let position_norm = position.moments.norm_sqr;
        let total_energy_rotating =
            rotation.map(|rotation| total_energy - rotation * position_norm);
        let chemical_potential = (kinetic_energy
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr;
        let chemical_potential_constraint = self
            .ground_state_effective_omega()
            .map(|omega| chemical_potential - omega * angular_momentum);
        let momentum_norm = momentum.norm_sqr;
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        let residual = self.residual_cpu(time, omega)?;
        let residual_constraint = self.residual_constraint_cpu(time)?;

        Ok(Observables2D1C {
            kinetic_energy,
            trap_energy: position.component_energy.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_rotating,
            chemical_potential: chemical_potential - rotation.unwrap_or(0.0),
            chemical_potential_constraint,
            angular_momentum,
            position_axes: (
                position.moments.x / position_norm,
                position.moments.y / position_norm,
            ),
            position_sqr_axes: (
                position.moments.x_sqr / position_norm,
                position.moments.y_sqr / position_norm,
            ),
            position_sqr: (position.moments.x_sqr + position.moments.y_sqr)
                / position_norm,
            momentum_axes: (
                momentum.px / momentum_norm,
                momentum.py / momentum_norm,
            ),
            momentum_sqr_axes: (
                momentum.px_sqr / momentum_norm,
                momentum.py_sqr / momentum_norm,
            ),
            momentum_sqr: (momentum.px_sqr + momentum.py_sqr) / momentum_norm,
            norm_sqr: position_norm,
            residual,
            residual_constraint,
        })
    }

    pub(crate) fn kinetic_energy_cpu(&mut self) -> f64 {
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
    }

    pub(crate) fn trap_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdy, |(i, j), psi_ij| {
            (self.comps.c1.v_ext)(
                (self.grid.x.pos[i], self.grid.y.pos[j]),
                time,
            ) * psi_ij.norm_sqr()
        })
    }

    pub(crate) fn interaction_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdy, |_, psi_ij| {
            (self.comps.e_int)(psi_ij.norm_sqr(), time)
        })
    }

    pub(crate) fn total_energy_cpu(&mut self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
            + position.component_energy.trap
            + position.interaction_energy
    }

    pub(crate) fn total_energy_rotating_cpu(
        &mut self,
        time: f64,
    ) -> Option<f64> {
        let omega = (self.frame.as_ref()?.omega)(time);
        let total_energy = self.total_energy_cpu(time);
        let angular_momentum = self.angular_momentum_cpu();
        Some(total_energy - omega * angular_momentum * self.norm_sqr_cpu())
    }

    pub(crate) fn chemical_potential_cpu(&mut self, time: f64) -> f64 {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        self.compute_chemical_potential_cpu(time, omega)
    }

    pub(crate) fn chemical_potential_constraint_cpu(
        &mut self,
        time: f64,
    ) -> Option<f64> {
        self.ground_state_effective_omega()
            .map(|omega| self.compute_chemical_potential_cpu(time, Some(omega)))
    }

    fn compute_chemical_potential_cpu(
        &mut self,
        time: f64,
        omega: Option<f64>,
    ) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let chemical_potential = (0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr)
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr;

        if let Some(omega) = omega {
            chemical_potential
                - omega
                    * self.angular_momentum_with_norm_cpu(
                        position.moments.norm_sqr,
                    )
        } else {
            chemical_potential
        }
    }

    pub(crate) fn angular_momentum_cpu(&mut self) -> f64 {
        let norm_sqr = self.norm_sqr_cpu();
        self.angular_momentum_with_norm_cpu(norm_sqr)
    }

    pub(crate) fn angular_momentum_with_norm_cpu(
        &mut self,
        norm_sqr: f64,
    ) -> f64 {
        two_dimensions::angular_momentum(
            &self.comps.c1.psi,
            &mut self.workspace.cpu1,
            &self.grid,
            norm_sqr,
        )
    }

    pub(crate) fn position_axes_cpu(&self) -> (f64, f64) {
        let moments =
            two_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (moments.x / moments.norm_sqr, moments.y / moments.norm_sqr)
    }

    pub(crate) fn position_sqr_axes_cpu(&self) -> (f64, f64) {
        let moments =
            two_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (
            moments.x_sqr / moments.norm_sqr,
            moments.y_sqr / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_cpu(&self) -> f64 {
        let moments =
            two_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (moments.x_sqr + moments.y_sqr) / moments.norm_sqr
    }

    pub(crate) fn momentum_axes_cpu(&mut self) -> (f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_axes_cpu(&mut self) -> (f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_cpu(&mut self) -> f64 {
        let momentum = self.momentum_quantities();
        (momentum.px_sqr + momentum.py_sqr) / momentum.norm_sqr
    }

    pub(crate) fn norm_sqr_cpu(&self) -> f64 {
        component_norm_sqr_cpu(&self.comps.c1.psi, self.grid.dxdy)
    }

    pub(crate) fn residual_cpu(
        &mut self,
        time: f64,
        omega: Option<f64>,
    ) -> Result<f64> {
        self.apply_gp_operator_cpu(time, omega);
        let h_psi = &mut self.workspace.cpu1;
        compute_residual_cpu(&self.comps.c1.psi, h_psi, self.grid.dxdy)
    }

    pub(crate) fn residual_constraint_cpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| self.residual_cpu(time, Some(omega)))
            .transpose()
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::indexed(&self.comps.c1.psi)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .fold(
                PositionQuantities::default,
                |mut quantities, ((i, j), psi_ij)| {
                    let density = psi_ij.norm_sqr();
                    let x = self.grid.x.pos[i];
                    let y = self.grid.y.pos[j];
                    let trap_potential = (self.comps.c1.v_ext)((x, y), time);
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
                    quantities.moments.add(x, y, density);

                    quantities
                },
            )
            .reduce(PositionQuantities::default, |mut left, right| {
                left.component_energy.merge(right.component_energy);
                left.interaction_energy += right.interaction_energy;
                left.moments.merge(right.moments);

                left
            });

        quantities.component_energy.scale(self.grid.dxdy);
        quantities.interaction_energy *= self.grid.dxdy;
        quantities.moments.scale(self.grid.dxdy);

        quantities
    }

    fn momentum_quantities(&mut self) -> MomentumQuantities {
        let psi_p = &mut self.workspace.cpu1;
        two_dimensions::momentum_quantities(
            &self.comps.c1.psi,
            psi_p,
            &self.grid,
        )
    }
}
