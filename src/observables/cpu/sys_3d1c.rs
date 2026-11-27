use ndarray::Zip;

use super::super::Observables3D1C;
use super::helpers::{ComponentPositionEnergy, compute_residual};
use super::three_dimensions::{self, MomentumQuantities, PositionMoments};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{component_norm_sqr_cpu, integrate_map};
use crate::system::System3D1C;

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component_energy: ComponentPositionEnergy,
    interaction_energy: f64,
    moments: PositionMoments,
}

impl Condensate<System3D1C> {
    pub(crate) fn observables_cpu(
        &mut self,
        time: f64,
    ) -> Result<Observables3D1C> {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let dipolar_energy = self.dipolar_energy_cpu(time)?;
        let kinetic_energy = 0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr);
        let total_energy = kinetic_energy
            + position.component_energy.trap
            + position.interaction_energy
            + dipolar_energy.unwrap_or_default();
        let chemical_potential = (kinetic_energy
            + position.component_energy.trap
            + position.component_energy.interaction_potential
            + 2.0 * dipolar_energy.unwrap_or_default())
            / position.moments.norm_sqr;
        let position_norm = position.moments.norm_sqr;
        let momentum_norm = momentum.norm_sqr;
        let angular_momentum_axes =
            self.angular_momentum_axes_with_norm_cpu(position_norm);
        let chemical_potential_constraint =
            self.ground_state_effective_omega().map(|omega| {
                chemical_potential
                    - (omega.0 * angular_momentum_axes.0
                        + omega.1 * angular_momentum_axes.1
                        + omega.2 * angular_momentum_axes.2)
            });
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        let rotation = omega.map(|omega| {
            omega.0 * angular_momentum_axes.0
                + omega.1 * angular_momentum_axes.1
                + omega.2 * angular_momentum_axes.2
        });
        let total_energy_rotating =
            rotation.map(|rotation| total_energy - rotation * position_norm);
        let residual = self.residual_with_dipolar_potential_cpu(time, omega);
        let residual_constraint =
            self.ground_state_effective_omega().map(|omega| {
                self.residual_with_dipolar_potential_cpu(time, Some(omega))
            });

        Ok(Observables3D1C {
            kinetic_energy,
            trap_energy: position.component_energy.trap,
            interaction_energy: position.interaction_energy,
            dipolar_energy,
            total_energy,
            total_energy_rotating,
            chemical_potential: chemical_potential
                - rotation.unwrap_or_default(),
            chemical_potential_constraint,
            angular_momentum_axes,
            position_axes: (
                position.moments.x / position_norm,
                position.moments.y / position_norm,
                position.moments.z / position_norm,
            ),
            position_sqr_axes: (
                position.moments.x_sqr / position_norm,
                position.moments.y_sqr / position_norm,
                position.moments.z_sqr / position_norm,
            ),
            position_sqr: (position.moments.x_sqr
                + position.moments.y_sqr
                + position.moments.z_sqr)
                / position_norm,
            momentum_axes: (
                momentum.px / momentum_norm,
                momentum.py / momentum_norm,
                momentum.pz / momentum_norm,
            ),
            momentum_sqr_axes: (
                momentum.px_sqr / momentum_norm,
                momentum.py_sqr / momentum_norm,
                momentum.pz_sqr / momentum_norm,
            ),
            momentum_sqr: (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
                / momentum_norm,
            norm_sqr: position_norm,
            residual,
            residual_constraint,
        })
    }

    pub(crate) fn kinetic_energy_cpu(&mut self) -> f64 {
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
    }

    pub(crate) fn trap_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(
            &self.comps.c1.psi,
            self.grid.dxdydz,
            |(i, j, k), psi_ijk| {
                (self.comps.c1.v_ext)(
                    (
                        self.grid.x.pos[i],
                        self.grid.y.pos[j],
                        self.grid.z.pos[k],
                    ),
                    time,
                ) * psi_ijk.norm_sqr()
            },
        )
    }

    pub(crate) fn interaction_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdydz, |_, psi_ijk| {
            (self.comps.e_int)(psi_ijk.norm_sqr(), time)
        })
    }

    pub(crate) fn interaction_potential_integral_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdydz, |_, psi_ijk| {
            (self.comps.c1.v_int)(psi_ijk.norm_sqr(), time) * psi_ijk.norm_sqr()
        })
    }

    pub(crate) fn dipolar_energy_cpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.update_dipolar_potential_cpu(time)?;
        let Some(dipolar) = &self.dipolar_interaction else {
            return Ok(None);
        };
        Ok(Some(
            0.5 * integrate_map(
                &self.comps.c1.psi,
                self.grid.dxdydz,
                |idx, psi_ijk| {
                    psi_ijk.norm_sqr() * dipolar.workspace_cpu[idx].re
                },
            ),
        ))
    }

    pub(crate) fn total_energy_cpu(&mut self, time: f64) -> Result<f64> {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let dipolar_energy = self.dipolar_energy_cpu(time)?.unwrap_or_default();
        Ok(0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.component_energy.trap
            + position.interaction_energy
            + dipolar_energy)
    }

    pub(crate) fn total_energy_rotating_cpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        let Some(frame) = &self.frame else {
            return Ok(None);
        };
        let omega = (frame.omega)(time);
        let total_energy = self.total_energy_cpu(time)?;
        let norm_sqr = self.norm_sqr_cpu();
        let angular_momentum_axes =
            self.angular_momentum_axes_with_norm_cpu(norm_sqr);
        Ok(Some(
            total_energy
                - (omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2)
                    * norm_sqr,
        ))
    }

    pub(crate) fn chemical_potential_cpu(&mut self, time: f64) -> Result<f64> {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        self.compute_chemical_potential_cpu(time, omega)
    }

    pub(crate) fn chemical_potential_constraint_cpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| self.compute_chemical_potential_cpu(time, Some(omega)))
            .transpose()
    }

    fn compute_chemical_potential_cpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> Result<f64> {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let dipolar_energy = self.dipolar_energy_cpu(time)?.unwrap_or_default();
        let chemical_potential = (0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.component_energy.trap
            + position.component_energy.interaction_potential
            + 2.0 * dipolar_energy)
            / position.moments.norm_sqr;

        if let Some(omega) = omega {
            let angular_momentum_axes = self
                .angular_momentum_axes_with_norm_cpu(position.moments.norm_sqr);
            Ok(chemical_potential
                - (omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2))
        } else {
            Ok(chemical_potential)
        }
    }

    pub(crate) fn angular_momentum_axes_cpu(&mut self) -> (f64, f64, f64) {
        let norm_sqr = self.norm_sqr_cpu();
        self.angular_momentum_axes_with_norm_cpu(norm_sqr)
    }

    pub(crate) fn angular_momentum_axes_with_norm_cpu(
        &mut self,
        norm_sqr: f64,
    ) -> (f64, f64, f64) {
        three_dimensions::angular_momentum_axes(
            &self.comps.c1.psi,
            &mut self.comps.workspace,
            &self.grid,
            norm_sqr,
        )
    }

    pub(crate) fn position_axes_cpu(&self) -> (f64, f64, f64) {
        let moments =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (
            moments.x / moments.norm_sqr,
            moments.y / moments.norm_sqr,
            moments.z / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_axes_cpu(&self) -> (f64, f64, f64) {
        let moments =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (
            moments.x_sqr / moments.norm_sqr,
            moments.y_sqr / moments.norm_sqr,
            moments.z_sqr / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_cpu(&self) -> f64 {
        let moments =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (moments.x_sqr + moments.y_sqr + moments.z_sqr) / moments.norm_sqr
    }

    pub(crate) fn momentum_axes_cpu(&mut self) -> (f64, f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
            momentum.pz / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_axes_cpu(&mut self) -> (f64, f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
            momentum.pz_sqr / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_cpu(&mut self) -> f64 {
        let momentum = self.momentum_quantities();
        (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            / momentum.norm_sqr
    }

    pub(crate) fn norm_sqr_cpu(&self) -> f64 {
        component_norm_sqr_cpu(&self.comps.c1.psi, self.grid.dxdydz)
    }

    pub(crate) fn residual_cpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> Result<f64> {
        self.update_dipolar_potential_cpu(time)?;
        Ok(self.residual_with_dipolar_potential_cpu(time, omega))
    }

    pub(crate) fn residual_constraint_cpu(
        &mut self,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| self.residual_cpu(time, Some(omega)))
            .transpose()
    }

    fn residual_with_dipolar_potential_cpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> f64 {
        self.apply_gp_operator_cpu(time, omega);
        compute_residual(
            &self.comps.c1.psi,
            &mut self.comps.workspace,
            self.grid.dxdydz,
        )
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::indexed(&self.comps.c1.psi).par_fold(
            PositionQuantities::default,
            |mut quantities, (i, j, k), psi_ijk| {
                let density = psi_ijk.norm_sqr();
                let x = self.grid.x.pos[i];
                let y = self.grid.y.pos[j];
                let z = self.grid.z.pos[k];
                let trap_potential = (self.comps.c1.v_ext)((x, y, z), time);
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
                quantities.moments.add(x, y, z, density);

                quantities
            },
            |mut left, right| {
                left.component_energy.merge(right.component_energy);
                left.interaction_energy += right.interaction_energy;
                left.moments.merge(right.moments);

                left
            },
        );

        quantities.component_energy.scale(self.grid.dxdydz);
        quantities.interaction_energy *= self.grid.dxdydz;
        quantities.moments.scale(self.grid.dxdydz);

        quantities
    }

    fn momentum_quantities(&mut self) -> MomentumQuantities {
        let psi_p = &mut self.comps.workspace;
        three_dimensions::momentum_quantities(
            &self.comps.c1.psi,
            psi_p,
            &self.grid,
        )
    }
}
