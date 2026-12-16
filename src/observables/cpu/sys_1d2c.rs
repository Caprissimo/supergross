use ndarray::Zip;
use ndarray::parallel::prelude::*;

use super::super::{ComponentObservables1D, Observables1D2C};
use super::helpers::{ComponentPositionEnergy, compute_residual_cpu};
use super::one_dimension::{self, MomentumQuantities, PositionMoments};
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::numerics::{
    MIN_PAR_LEN, component_norm_sqr_cpu, integrate_map, integrate_map2,
};
use crate::system::System1D2C;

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

fn mean_position(
    position1: PositionMoments,
    position2: PositionMoments,
) -> f64 {
    (position1.x + position2.x) / (position1.norm_sqr + position2.norm_sqr)
}

fn mean_momentum(
    momentum1: MomentumQuantities,
    momentum2: MomentumQuantities,
) -> f64 {
    (momentum1.momentum_integral + momentum2.momentum_integral)
        / (momentum1.norm_sqr + momentum2.norm_sqr)
}

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
    residual_constraint: Option<f64>,
    velocity: f64,
    constraint_velocity: Option<f64>,
) -> ComponentObservables1D {
    let kinetic_energy = 0.5 * mass_inv * momentum.momentum_sqr_integral;
    let norm_sqr = position.moments.norm_sqr;
    let chemical_potential_integral = kinetic_energy
        + position.energy.trap
        + position.energy.interaction_potential;

    ComponentObservables1D {
        kinetic_energy,
        trap_energy: position.energy.trap,
        chemical_potential: (chemical_potential_integral
            - velocity * momentum.momentum_integral)
            / norm_sqr,
        chemical_potential_constraint: constraint_velocity.map(|v| {
            (chemical_potential_integral - v * momentum.momentum_integral)
                / norm_sqr
        }),
        position: position.moments.x / norm_sqr,
        position_sqr: position.moments.x_sqr / norm_sqr,
        momentum: momentum.momentum_integral / momentum.norm_sqr,
        momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
        norm_sqr,
        residual,
        residual_constraint,
    }
}

impl Condensate<System1D2C> {
    pub(crate) fn observables_cpu(
        &mut self,
        time: f64,
    ) -> Result<Observables1D2C> {
        let position = self.position_quantities(time);
        let momentum1 = self.momentum_quantities(ComponentId::First);
        let momentum2 = self.momentum_quantities(ComponentId::Second);
        let frame_velocity =
            self.frame.as_ref().map(|frame| (frame.velocity)(time));
        let velocity = frame_velocity.unwrap_or(0.0);
        let constraint_velocity = self.ground_state_effective_velocity();
        let residual1 =
            self.residual_cpu(ComponentId::First, time, velocity)?;
        let residual2 =
            self.residual_cpu(ComponentId::Second, time, velocity)?;
        let component1 = component_observables(
            position.component1,
            momentum1,
            self.comps.c1.mass_inv,
            residual1,
            self.residual_constraint_cpu(ComponentId::First, time)?,
            velocity,
            constraint_velocity,
        );
        let component2 = component_observables(
            position.component2,
            momentum2,
            self.comps.c2.mass_inv,
            residual2,
            self.residual_constraint_cpu(ComponentId::Second, time)?,
            velocity,
            constraint_velocity,
        );

        let total_energy = component1.kinetic_energy
            + component2.kinetic_energy
            + component1.trap_energy
            + component2.trap_energy
            + position.interaction_energy;
        Ok(Observables1D2C {
            component1,
            component2,
            interaction_energy: position.interaction_energy,
            total_energy,
            total_energy_moving: frame_velocity.map(|v| {
                total_energy
                    - v * (momentum1.momentum_integral
                        + momentum2.momentum_integral)
            }),
            mean_position: mean_position(
                position.component1.moments,
                position.component2.moments,
            ),
            mean_momentum: mean_momentum(momentum1, momentum2),
        })
    }

    pub(crate) fn kinetic_energy_cpu(&mut self, component: ComponentId) -> f64 {
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        0.5 * mass_inv
            * self.momentum_quantities(component).momentum_sqr_integral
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
        integrate_map(&selected.psi, self.grid.x.spacing, |i, psi_i| {
            (selected.v_ext)(self.grid.x.pos[i], time) * psi_i.norm_sqr()
        })
    }

    pub(crate) fn chemical_potential_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> f64 {
        let velocity = self
            .frame
            .as_ref()
            .map_or(0.0, |frame| (frame.velocity)(time));
        self.compute_chemical_potential_cpu(component, time, velocity)
    }

    pub(crate) fn chemical_potential_constraint_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Option<f64> {
        self.ground_state_effective_velocity().map(|velocity| {
            self.compute_chemical_potential_cpu(component, time, velocity)
        })
    }

    fn compute_chemical_potential_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        velocity: f64,
    ) -> f64 {
        let position = self.component_position_quantities(component, time);
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities(component);
        (0.5 * mass_inv * momentum.momentum_sqr_integral
            + position.energy.trap
            + position.energy.interaction_potential
            - velocity * momentum.momentum_integral)
            / position.moments.norm_sqr
    }

    pub(crate) fn position_cpu(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = one_dimension::position_moments(psi, &self.grid);
        moments.x / moments.norm_sqr
    }

    pub(crate) fn position_sqr_cpu(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = one_dimension::position_moments(psi, &self.grid);
        moments.x_sqr / moments.norm_sqr
    }

    pub(crate) fn momentum_cpu(&mut self, component: ComponentId) -> f64 {
        let momentum = self.momentum_quantities(component);
        momentum.momentum_integral / momentum.norm_sqr
    }

    pub(crate) fn momentum_sqr_cpu(&mut self, component: ComponentId) -> f64 {
        let momentum = self.momentum_quantities(component);
        momentum.momentum_sqr_integral / momentum.norm_sqr
    }

    pub(crate) fn norm_sqr_cpu(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        component_norm_sqr_cpu(psi, self.grid.x.spacing)
    }

    pub(crate) fn residual_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        velocity: f64,
    ) -> Result<f64> {
        self.apply_gp_operator_cpu(component, time, velocity);
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let h_psi = &mut self.workspace.cpu1;
        compute_residual_cpu(psi, h_psi, self.grid.x.spacing)
    }

    pub(crate) fn residual_constraint_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) -> Result<Option<f64>> {
        self.ground_state_effective_velocity()
            .map(|velocity| self.residual_cpu(component, time, velocity))
            .transpose()
    }

    pub(crate) fn interaction_energy_cpu(&self, time: f64) -> f64 {
        integrate_map2(
            &self.comps.c1.psi,
            &self.comps.c2.psi,
            self.grid.x.spacing,
            |_, psi1_i, psi2_i| {
                (self.comps.e_int)((psi1_i.norm_sqr(), psi2_i.norm_sqr()), time)
            },
        )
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
        let momentum1 = self.momentum_quantities(ComponentId::First);
        let momentum2 = self.momentum_quantities(ComponentId::Second);
        0.5 * self.comps.c1.mass_inv * momentum1.momentum_sqr_integral
            + 0.5 * self.comps.c2.mass_inv * momentum2.momentum_sqr_integral
            + position.component1.energy.trap
            + position.component2.energy.trap
            + position.interaction_energy
            - velocity.map_or(0.0, |v| {
                v * (momentum1.momentum_integral + momentum2.momentum_integral)
            })
    }

    pub(crate) fn mean_position_cpu(&self) -> f64 {
        let position1 =
            one_dimension::position_moments(&self.comps.c1.psi, &self.grid);
        let position2 =
            one_dimension::position_moments(&self.comps.c2.psi, &self.grid);
        mean_position(position1, position2)
    }

    pub(crate) fn mean_momentum_cpu(&mut self) -> f64 {
        let momentum1 = self.momentum_quantities(ComponentId::First);
        let momentum2 = self.momentum_quantities(ComponentId::Second);
        mean_momentum(momentum1, momentum2)
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::from(&self.comps.c1.psi)
            .and(&self.comps.c2.psi)
            .and(&self.grid.x.pos)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .fold(
                PositionQuantities::default,
                |mut quantities, (psi1_i, psi2_i, &x)| {
                    let n1 = psi1_i.norm_sqr();
                    let n2 = psi2_i.norm_sqr();
                    let densities = (n1, n2);

                    quantities.component1.energy.add(
                        (self.comps.c1.v_ext)(x, time),
                        (self.comps.c1.v_int)(densities, time),
                        n1,
                    );
                    quantities.component2.energy.add(
                        (self.comps.c2.v_ext)(x, time),
                        (self.comps.c2.v_int)(densities, time),
                        n2,
                    );
                    quantities.component1.moments.add(x, n1);
                    quantities.component2.moments.add(x, n2);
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
        quantities.component1.scale(self.grid.x.spacing);
        quantities.component2.scale(self.grid.x.spacing);
        quantities.interaction_energy *= self.grid.x.spacing;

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
        let mut quantities = Zip::from(&selected.psi)
            .and(&other.psi)
            .and(&self.grid.x.pos)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .fold(
                ComponentPositionQuantities::default,
                |mut quantities, (selected_i, other_i, &x)| {
                    let selected_density = selected_i.norm_sqr();
                    let other_density = other_i.norm_sqr();
                    let densities = match component {
                        ComponentId::First => (selected_density, other_density),
                        ComponentId::Second => {
                            (other_density, selected_density)
                        }
                    };
                    quantities.energy.add(
                        (selected.v_ext)(x, time),
                        (selected.v_int)(densities, time),
                        selected_density,
                    );
                    quantities.moments.add(x, selected_density);
                    quantities
                },
            )
            .reduce(ComponentPositionQuantities::default, |mut left, right| {
                left.merge(right);
                left
            });
        quantities.scale(self.grid.x.spacing);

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
        one_dimension::momentum_quantities(psi, workspace, &self.grid)
    }
}
