use ndarray::Zip;
use ndarray::parallel::prelude::*;

use super::super::{ComponentObservables3D, Observables3D2C};
use super::helpers::{ComponentPositionEnergy, compute_residual_cpu};
use super::three_dimensions::{self, MomentumQuantities, PositionMoments};
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{
    MIN_PAR_LEN, component_norm_sqr_cpu, integrate_map, integrate_map2,
};
use crate::system::System3D2C;

#[derive(Debug, Default, Clone, Copy)]
struct ComponentPositionQuantities {
    energy: ComponentPositionEnergy,
    moments: PositionMoments,
}

impl ComponentPositionQuantities {
    fn merge(&mut self, other: Self) {
        self.energy.merge(other.energy);
        self.moments.merge(other.moments);
    }

    fn scale(&mut self, weight: f64) {
        self.energy.scale(weight);
        self.moments.scale(weight);
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component1: ComponentPositionQuantities,
    component2: ComponentPositionQuantities,
    interaction_energy: f64,
}

fn mean_position_axes(
    position1: PositionMoments,
    position2: PositionMoments,
) -> (f64, f64, f64) {
    let norm_sqr = position1.norm_sqr + position2.norm_sqr;
    (
        (position1.x + position2.x) / norm_sqr,
        (position1.y + position2.y) / norm_sqr,
        (position1.z + position2.z) / norm_sqr,
    )
}

fn mean_momentum_axes(
    momentum1: MomentumQuantities,
    momentum2: MomentumQuantities,
) -> (f64, f64, f64) {
    let norm_sqr = momentum1.norm_sqr + momentum2.norm_sqr;
    (
        (momentum1.px + momentum2.px) / norm_sqr,
        (momentum1.py + momentum2.py) / norm_sqr,
        (momentum1.pz + momentum2.pz) / norm_sqr,
    )
}

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
    residual_constraint: Option<f64>,
    angular_momentum_integral: (f64, f64, f64),
    omega: Option<(f64, f64, f64)>,
    constraint_omega: Option<(f64, f64, f64)>,
) -> ComponentObservables3D {
    let kinetic_energy =
        0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr);
    let norm_sqr = position.moments.norm_sqr;
    let angular_momentum_axes = (
        angular_momentum_integral.0 / norm_sqr,
        angular_momentum_integral.1 / norm_sqr,
        angular_momentum_integral.2 / norm_sqr,
    );
    let chemical_potential = (kinetic_energy
        + position.energy.trap
        + position.energy.interaction_potential)
        / norm_sqr;

    ComponentObservables3D {
        kinetic_energy,
        trap_energy: position.energy.trap,
        chemical_potential: chemical_potential
            - omega.map_or(0.0, |omega| {
                omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2
            }),
        chemical_potential_constraint: constraint_omega.map(|omega| {
            chemical_potential
                - (omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2)
        }),
        angular_momentum_axes,
        position_axes: (
            position.moments.x / norm_sqr,
            position.moments.y / norm_sqr,
            position.moments.z / norm_sqr,
        ),
        position_sqr_axes: (
            position.moments.x_sqr / norm_sqr,
            position.moments.y_sqr / norm_sqr,
            position.moments.z_sqr / norm_sqr,
        ),
        position_sqr: (position.moments.x_sqr
            + position.moments.y_sqr
            + position.moments.z_sqr)
            / norm_sqr,
        momentum_axes: (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
            momentum.pz / momentum.norm_sqr,
        ),
        momentum_sqr_axes: (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
            momentum.pz_sqr / momentum.norm_sqr,
        ),
        momentum_sqr: (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            / momentum.norm_sqr,
        norm_sqr,
        residual,
        residual_constraint,
    }
}

impl Condensate<System3D2C> {
    pub(crate) fn observables_cpu(
        &mut self,
        time: f64,
    ) -> Result<Observables3D2C> {
        let position = self.position_quantities(time);
        let momentum1 = self.momentum_quantities(ComponentId::First);
        let momentum2 = self.momentum_quantities(ComponentId::Second);
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        let constraint_omega = self.ground_state_effective_omega();
        let residual1 = self.residual_cpu(ComponentId::First, time, omega)?;
        let residual2 = self.residual_cpu(ComponentId::Second, time, omega)?;
        let angular_momentum_integral1 =
            self.angular_momentum_axes_with_norm_cpu(ComponentId::First, 1.0);
        let angular_momentum_integral2 =
            self.angular_momentum_axes_with_norm_cpu(ComponentId::Second, 1.0);
        let component1 = component_observables(
            position.component1,
            momentum1,
            self.comps.c1.mass_inv,
            residual1,
            self.residual_constraint_cpu(ComponentId::First, time)?,
            angular_momentum_integral1,
            omega,
            constraint_omega,
        );
        let component2 = component_observables(
            position.component2,
            momentum2,
            self.comps.c2.mass_inv,
            residual2,
            self.residual_constraint_cpu(ComponentId::Second, time)?,
            angular_momentum_integral2,
            omega,
            constraint_omega,
        );

        let total_energy = component1.kinetic_energy
            + component2.kinetic_energy
            + component1.trap_energy
            + component2.trap_energy
            + position.interaction_energy;
        let angular_momentum_integral = (
            angular_momentum_integral1.0 + angular_momentum_integral2.0,
            angular_momentum_integral1.1 + angular_momentum_integral2.1,
            angular_momentum_integral1.2 + angular_momentum_integral2.2,
        );
        let norm_sqr = component1.norm_sqr + component2.norm_sqr;
        Ok(Observables3D2C {
            component1,
            component2,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_rotating: omega.map(|omega| {
                total_energy
                    - (omega.0 * angular_momentum_integral.0
                        + omega.1 * angular_momentum_integral.1
                        + omega.2 * angular_momentum_integral.2)
            }),
            mean_angular_momentum_axes: (
                angular_momentum_integral.0 / norm_sqr,
                angular_momentum_integral.1 / norm_sqr,
                angular_momentum_integral.2 / norm_sqr,
            ),
            mean_position_axes: mean_position_axes(
                position.component1.moments,
                position.component2.moments,
            ),
            mean_momentum_axes: mean_momentum_axes(momentum1, momentum2),
        })
    }

    pub(crate) fn kinetic_energy_cpu(&mut self, component: ComponentId) -> f64 {
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities(component);
        0.5 * mass_inv * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
    }

    pub(crate) fn trap_energy_cpu(
        &self,
        component: ComponentId,
        time: f64,
    ) -> f64 {
        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        integrate_map(&selected.psi, self.grid.dxdydz, |(i, j, k), psi_ijk| {
            (selected.v_ext)(
                (self.grid.x.pos[i], self.grid.y.pos[j], self.grid.z.pos[k]),
                time,
            ) * psi_ijk.norm_sqr()
        })
    }

    pub(crate) fn chemical_potential_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> f64 {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        self.compute_chemical_potential_cpu(component, time, omega)
    }

    pub(crate) fn chemical_potential_constraint_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Option<f64> {
        self.ground_state_effective_omega().map(|omega| {
            self.compute_chemical_potential_cpu(component, time, Some(omega))
        })
    }

    fn compute_chemical_potential_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> f64 {
        let position = self.component_position_quantities(component, time);
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities(component);
        let chemical_potential = (0.5
            * mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.energy.trap
            + position.energy.interaction_potential)
            / position.moments.norm_sqr;
        chemical_potential
            - omega.map_or(0.0, |omega| {
                let angular_momentum_axes = self
                    .angular_momentum_axes_with_norm_cpu(
                        component,
                        position.moments.norm_sqr,
                    );
                omega.0 * angular_momentum_axes.0
                    + omega.1 * angular_momentum_axes.1
                    + omega.2 * angular_momentum_axes.2
            })
    }

    pub(crate) fn angular_momentum_axes_cpu(
        &mut self,
        component: ComponentId,
    ) -> (f64, f64, f64) {
        let norm_sqr = self.norm_sqr_cpu(component);
        self.angular_momentum_axes_with_norm_cpu(component, norm_sqr)
    }

    fn angular_momentum_axes_with_norm_cpu(
        &mut self,
        component: ComponentId,
        norm_sqr: f64,
    ) -> (f64, f64, f64) {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        three_dimensions::angular_momentum_axes(
            psi,
            &mut self.workspace.cpu1,
            &self.grid,
            norm_sqr,
        )
    }

    pub(crate) fn position_axes_cpu(
        &self,
        component: ComponentId,
    ) -> (f64, f64, f64) {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = three_dimensions::position_moments(psi, &self.grid);
        (
            moments.x / moments.norm_sqr,
            moments.y / moments.norm_sqr,
            moments.z / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_axes_cpu(
        &self,
        component: ComponentId,
    ) -> (f64, f64, f64) {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = three_dimensions::position_moments(psi, &self.grid);
        (
            moments.x_sqr / moments.norm_sqr,
            moments.y_sqr / moments.norm_sqr,
            moments.z_sqr / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_cpu(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = three_dimensions::position_moments(psi, &self.grid);
        (moments.x_sqr + moments.y_sqr + moments.z_sqr) / moments.norm_sqr
    }

    pub(crate) fn momentum_axes_cpu(
        &mut self,
        component: ComponentId,
    ) -> (f64, f64, f64) {
        let momentum = self.momentum_quantities(component);
        (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
            momentum.pz / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_axes_cpu(
        &mut self,
        component: ComponentId,
    ) -> (f64, f64, f64) {
        let momentum = self.momentum_quantities(component);
        (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
            momentum.pz_sqr / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_cpu(&mut self, component: ComponentId) -> f64 {
        let momentum = self.momentum_quantities(component);
        (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            / momentum.norm_sqr
    }

    pub(crate) fn norm_sqr_cpu(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        component_norm_sqr_cpu(psi, self.grid.dxdydz)
    }

    pub(crate) fn residual_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) -> Result<f64> {
        self.apply_gp_operator_cpu(component, time, omega);
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let h_psi = &mut self.workspace.cpu1;
        compute_residual_cpu(psi, h_psi, self.grid.dxdydz)
    }

    pub(crate) fn residual_constraint_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_omega()
            .map(|omega| self.residual_cpu(component, time, Some(omega)))
            .transpose()
    }

    pub(crate) fn interaction_energy_cpu(&self, time: f64) -> f64 {
        integrate_map2(
            &self.comps.c1.psi,
            &self.comps.c2.psi,
            self.grid.dxdydz,
            |_, psi1_i, psi2_i| {
                (self.comps.e_int)((psi1_i.norm_sqr(), psi2_i.norm_sqr()), time)
            },
        )
    }

    pub(crate) fn total_energy_cpu(&mut self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum1 = self.momentum_quantities(ComponentId::First);
        let momentum2 = self.momentum_quantities(ComponentId::Second);
        0.5 * self.comps.c1.mass_inv
            * (momentum1.px_sqr + momentum1.py_sqr + momentum1.pz_sqr)
            + 0.5
                * self.comps.c2.mass_inv
                * (momentum2.px_sqr + momentum2.py_sqr + momentum2.pz_sqr)
            + position.component1.energy.trap
            + position.component2.energy.trap
            + position.interaction_energy
    }

    pub(crate) fn total_energy_rotating_cpu(
        &mut self,
        time: f64,
    ) -> Option<f64> {
        let omega = (self.frame.as_ref()?.omega)(time);
        let total_energy = self.total_energy_cpu(time);
        let norm1 = self.norm_sqr_cpu(ComponentId::First);
        let norm2 = self.norm_sqr_cpu(ComponentId::Second);
        let angular1 =
            self.angular_momentum_axes_with_norm_cpu(ComponentId::First, norm1);
        let angular2 = self
            .angular_momentum_axes_with_norm_cpu(ComponentId::Second, norm2);
        Some(
            total_energy
                - norm1
                    * (omega.0 * angular1.0
                        + omega.1 * angular1.1
                        + omega.2 * angular1.2)
                - norm2
                    * (omega.0 * angular2.0
                        + omega.1 * angular2.1
                        + omega.2 * angular2.2),
        )
    }

    pub(crate) fn mean_angular_momentum_axes_cpu(&mut self) -> (f64, f64, f64) {
        let norm_sqr = self.norm_sqr_cpu(ComponentId::First)
            + self.norm_sqr_cpu(ComponentId::Second);
        self.mean_angular_momentum_axes_with_norm_cpu(norm_sqr)
    }

    pub(crate) fn mean_angular_momentum_axes_normalized_cpu(
        &mut self,
    ) -> (f64, f64, f64) {
        let norm_sqr =
            self.comps.c1.normalization + self.comps.c2.normalization;
        self.mean_angular_momentum_axes_with_norm_cpu(norm_sqr)
    }

    fn mean_angular_momentum_axes_with_norm_cpu(
        &mut self,
        norm_sqr: f64,
    ) -> (f64, f64, f64) {
        let angular1 = self
            .angular_momentum_axes_with_norm_cpu(ComponentId::First, norm_sqr);
        let angular2 = self
            .angular_momentum_axes_with_norm_cpu(ComponentId::Second, norm_sqr);
        (
            angular1.0 + angular2.0,
            angular1.1 + angular2.1,
            angular1.2 + angular2.2,
        )
    }

    pub(crate) fn mean_position_axes_cpu(&self) -> (f64, f64, f64) {
        let position1 =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        let position2 =
            three_dimensions::position_moments(&self.comps.c2.psi, &self.grid);
        mean_position_axes(position1, position2)
    }

    pub(crate) fn mean_momentum_axes_cpu(&mut self) -> (f64, f64, f64) {
        let momentum1 = self.momentum_quantities(ComponentId::First);
        let momentum2 = self.momentum_quantities(ComponentId::Second);
        mean_momentum_axes(momentum1, momentum2)
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::indexed(&self.comps.c1.psi)
            .and(&self.comps.c2.psi)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .fold(
                PositionQuantities::default,
                |mut quantities, ((i, j, k), psi1_i, psi2_i)| {
                    let x = self.grid.x.pos[i];
                    let y = self.grid.y.pos[j];
                    let z = self.grid.z.pos[k];
                    let n1 = psi1_i.norm_sqr();
                    let n2 = psi2_i.norm_sqr();
                    let densities = (n1, n2);

                    quantities.component1.energy.add(
                        (self.comps.c1.v_ext)((x, y, z), time),
                        (self.comps.c1.v_int)(densities, time),
                        n1,
                    );
                    quantities.component2.energy.add(
                        (self.comps.c2.v_ext)((x, y, z), time),
                        (self.comps.c2.v_int)(densities, time),
                        n2,
                    );
                    quantities.component1.moments.add(x, y, z, n1);
                    quantities.component2.moments.add(x, y, z, n2);
                    quantities.interaction_energy +=
                        (self.comps.e_int)(densities, time);

                    quantities
                },
            )
            .reduce(PositionQuantities::default, |mut left, right| {
                left.component1.merge(right.component1);
                left.component2.merge(right.component2);
                left.interaction_energy += right.interaction_energy;
                left
            });
        quantities.component1.scale(self.grid.dxdydz);
        quantities.component2.scale(self.grid.dxdydz);
        quantities.interaction_energy *= self.grid.dxdydz;

        quantities
    }

    fn component_position_quantities(
        &self,
        component: ComponentId,
        time: f64,
    ) -> ComponentPositionQuantities {
        let (selected, other) = match component {
            ComponentId::First => (&self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&self.comps.c2, &self.comps.c1),
        };
        let mut quantities = Zip::indexed(&selected.psi)
            .and(&other.psi)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .fold(
                ComponentPositionQuantities::default,
                |mut quantities, ((i, j, k), selected_i, other_i)| {
                    let x = self.grid.x.pos[i];
                    let y = self.grid.y.pos[j];
                    let z = self.grid.z.pos[k];
                    let selected_density = selected_i.norm_sqr();
                    let other_density = other_i.norm_sqr();
                    let densities = match component {
                        ComponentId::First => (selected_density, other_density),
                        ComponentId::Second => {
                            (other_density, selected_density)
                        }
                    };
                    quantities.energy.add(
                        (selected.v_ext)((x, y, z), time),
                        (selected.v_int)(densities, time),
                        selected_density,
                    );
                    quantities.moments.add(x, y, z, selected_density);
                    quantities
                },
            )
            .reduce(ComponentPositionQuantities::default, |mut left, right| {
                left.merge(right);
                left
            });
        quantities.scale(self.grid.dxdydz);

        quantities
    }

    fn momentum_quantities(
        &mut self,
        component: ComponentId,
    ) -> MomentumQuantities {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let workspace = &mut self.workspace.cpu1;
        three_dimensions::momentum_quantities(psi, workspace, &self.grid)
    }
}
