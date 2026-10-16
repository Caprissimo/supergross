use std::fmt;

use ndarray::Zip;

use super::helpers::{ComponentPositionEnergy, compute_residual};
use super::one_dimension::{self, MomentumQuantities, PositionMoments};
use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::numerics::{component_norm_sqr, integrate_map, integrate_map2};
use crate::system::System1D2C;

#[derive(Debug, Clone, Copy)]
pub struct ComponentObservables1D {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub chemical_potential: f64,
    pub position: f64,
    pub position_sqr: f64,
    pub momentum: f64,
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
}

impl fmt::Display for ComponentObservables1D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision().unwrap_or(6);
        let entries = [
            ("Kinetic energy:", self.kinetic_energy),
            ("Trap energy:", self.trap_energy),
            ("Chemical potential:", self.chemical_potential),
            ("Position:", self.position),
            ("Position squared:", self.position_sqr),
            ("Momentum:", self.momentum),
            ("Momentum squared:", self.momentum_sqr),
            ("Norm squared:", self.norm_sqr),
            ("Residual:", self.residual),
        ];

        for (index, (label, value)) in entries.iter().enumerate() {
            if index > 0 {
                writeln!(f)?;
            }
            write!(f, "{label:<20}")?;
            if !value.is_sign_negative() {
                write!(f, " ")?;
            }
            write!(f, "{value:.decimals$e}")?;
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Observables1D2C {
    pub component1: ComponentObservables1D,
    pub component2: ComponentObservables1D,
    pub interaction_energy: f64,
    pub total_energy: f64,
}

impl fmt::Display for Observables1D2C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision().unwrap_or(6);
        write!(
            f,
            "Component 1:\n{:.decimals$}\n\nComponent 2:\n{:.decimals$}",
            self.component1, self.component2
        )?;
        let entries = [
            ("Interaction energy:", self.interaction_energy),
            ("Total energy:", self.total_energy),
        ];
        for (index, (label, value)) in entries.iter().enumerate() {
            if index == 0 {
                writeln!(f)?;
            }
            writeln!(f)?;
            write!(f, "{label:<20}")?;
            if !value.is_sign_negative() {
                write!(f, " ")?;
            }
            write!(f, "{value:.decimals$e}")?;
        }

        Ok(())
    }
}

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

fn component_observables(
    position: ComponentPositionQuantities,
    momentum: MomentumQuantities,
    mass_inv: f64,
    residual: f64,
) -> ComponentObservables1D {
    let kinetic_energy = 0.5 * mass_inv * momentum.momentum_sqr_integral;
    let norm_sqr = position.moments.norm_sqr;

    ComponentObservables1D {
        kinetic_energy,
        trap_energy: position.energy.trap,
        chemical_potential: (kinetic_energy
            + position.energy.trap
            + position.energy.interaction_potential)
            / norm_sqr,
        position: position.moments.x / norm_sqr,
        position_sqr: position.moments.x_sqr / norm_sqr,
        momentum: momentum.momentum_integral / momentum.norm_sqr,
        momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
        norm_sqr,
        residual,
    }
}

impl Condensate<System1D2C> {
    pub fn observables(&self, time: f64) -> Observables1D2C {
        let position = self.position_quantities(time);
        let (momentum1, momentum2) = self.momentum_quantities_pair();
        let (residual1, residual2) = self.residuals(time);
        let component1 = component_observables(
            position.component1,
            momentum1,
            self.comps.c1.mass_inv,
            residual1,
        );
        let component2 = component_observables(
            position.component2,
            momentum2,
            self.comps.c2.mass_inv,
            residual2,
        );

        Observables1D2C {
            total_energy: component1.kinetic_energy
                + component2.kinetic_energy
                + component1.trap_energy
                + component2.trap_energy
                + position.interaction_energy,
            interaction_energy: position.interaction_energy,
            component1,
            component2,
        }
    }

    pub fn kinetic_energy(&self, component: ComponentId) -> f64 {
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        0.5 * mass_inv
            * self.momentum_quantities(component).momentum_sqr_integral
    }

    pub fn trap_energy(&self, component: ComponentId, time: f64) -> f64 {
        let selected = match component {
            ComponentId::First => &self.comps.c1,
            ComponentId::Second => &self.comps.c2,
        };
        integrate_map(&selected.psi, self.grid.x.spacing, |i, psi_i| {
            (selected.v_ext)(self.grid.x.pos[i], time) * psi_i.norm_sqr()
        })
    }

    pub fn interaction_energy(&self, time: f64) -> f64 {
        integrate_map2(
            &self.comps.c1.psi,
            &self.comps.c2.psi,
            self.grid.x.spacing,
            |_, psi1_i, psi2_i| {
                (self.comps.e_int)((psi1_i.norm_sqr(), psi2_i.norm_sqr()), time)
            },
        )
    }

    pub fn interaction_potential_integral(
        &self,
        component: ComponentId,
        time: f64,
    ) -> f64 {
        let (selected, other) = match component {
            ComponentId::First => (&self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&self.comps.c2, &self.comps.c1),
        };
        integrate_map2(
            &selected.psi,
            &other.psi,
            self.grid.x.spacing,
            |_, selected_i, other_i| {
                let selected_density = selected_i.norm_sqr();
                let other_density = other_i.norm_sqr();
                let densities = match component {
                    ComponentId::First => (selected_density, other_density),
                    ComponentId::Second => (other_density, selected_density),
                };
                (selected.v_int)(densities, time) * selected_density
            },
        )
    }

    pub fn total_energy(&self, time: f64) -> f64 {
        let (trap1, trap2, interaction) = Zip::from(&self.comps.c1.psi)
            .and(&self.comps.c2.psi)
            .and(&self.grid.x.pos)
            .par_fold(
                || (0.0, 0.0, 0.0),
                |(trap1, trap2, interaction), psi1_i, psi2_i, &x| {
                    let n1 = psi1_i.norm_sqr();
                    let n2 = psi2_i.norm_sqr();
                    (
                        trap1 + (self.comps.c1.v_ext)(x, time) * n1,
                        trap2 + (self.comps.c2.v_ext)(x, time) * n2,
                        interaction + (self.comps.e_int)((n1, n2), time),
                    )
                },
                |left, right| {
                    (left.0 + right.0, left.1 + right.1, left.2 + right.2)
                },
            );
        let (momentum1, momentum2) = self.momentum_quantities_pair();
        0.5 * self.comps.c1.mass_inv * momentum1.momentum_sqr_integral
            + 0.5 * self.comps.c2.mass_inv * momentum2.momentum_sqr_integral
            + self.grid.x.spacing * (trap1 + trap2 + interaction)
    }

    pub fn chemical_potential(&self, component: ComponentId, time: f64) -> f64 {
        let position = self.component_position_quantities(component, time);
        let mass_inv = match component {
            ComponentId::First => self.comps.c1.mass_inv,
            ComponentId::Second => self.comps.c2.mass_inv,
        };
        let momentum = self.momentum_quantities(component);
        (0.5 * mass_inv * momentum.momentum_sqr_integral
            + position.energy.trap
            + position.energy.interaction_potential)
            / position.moments.norm_sqr
    }

    pub fn position(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = one_dimension::position_moments(psi, &self.grid);
        moments.x / moments.norm_sqr
    }

    pub fn position_sqr(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let moments = one_dimension::position_moments(psi, &self.grid);
        moments.x_sqr / moments.norm_sqr
    }

    pub fn momentum(&self, component: ComponentId) -> f64 {
        let momentum = self.momentum_quantities(component);
        momentum.momentum_integral / momentum.norm_sqr
    }

    pub fn momentum_sqr(&self, component: ComponentId) -> f64 {
        let momentum = self.momentum_quantities(component);
        momentum.momentum_sqr_integral / momentum.norm_sqr
    }

    pub fn norm_sqr(&self, component: ComponentId) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        component_norm_sqr(psi, self.grid.x.spacing)
    }

    pub fn residual(&self, component: ComponentId, time: f64) -> f64 {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let mut h_psi = self.comps.workspace.lock().unwrap();
        self.apply_gpe_operator_into(component, psi, time, &mut h_psi);
        compute_residual(psi, &mut h_psi, self.grid.x.spacing)
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::from(&self.comps.c1.psi)
            .and(&self.comps.c2.psi)
            .and(&self.grid.x.pos)
            .par_fold(
                PositionQuantities::default,
                |mut quantities, psi1_i, psi2_i, &x| {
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
                |mut left, right| {
                    left.component1.merge(right.component1);
                    left.component2.merge(right.component2);
                    left.interaction_energy += right.interaction_energy;
                    left
                },
            );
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
            .par_fold(
                ComponentPositionQuantities::default,
                |mut quantities, selected_i, other_i, &x| {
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
                |mut left, right| {
                    left.merge(right);
                    left
                },
            );
        quantities.scale(self.grid.x.spacing);

        quantities
    }

    fn momentum_quantities(
        &self,
        component: ComponentId,
    ) -> MomentumQuantities {
        let psi = match component {
            ComponentId::First => &self.comps.c1.psi,
            ComponentId::Second => &self.comps.c2.psi,
        };
        let mut workspace = self.comps.workspace.lock().unwrap();
        one_dimension::momentum_quantities(psi, &mut workspace, &self.grid)
    }

    fn momentum_quantities_pair(
        &self,
    ) -> (MomentumQuantities, MomentumQuantities) {
        let mut workspace = self.comps.workspace.lock().unwrap();
        let first = one_dimension::momentum_quantities(
            &self.comps.c1.psi,
            &mut workspace,
            &self.grid,
        );
        let second = one_dimension::momentum_quantities(
            &self.comps.c2.psi,
            &mut workspace,
            &self.grid,
        );
        (first, second)
    }

    fn residuals(&self, time: f64) -> (f64, f64) {
        let mut h_psi = self.comps.workspace.lock().unwrap();
        self.apply_gpe_operator_into(
            ComponentId::First,
            &self.comps.c1.psi,
            time,
            &mut h_psi,
        );
        let first = compute_residual(
            &self.comps.c1.psi,
            &mut h_psi,
            self.grid.x.spacing,
        );
        self.apply_gpe_operator_into(
            ComponentId::Second,
            &self.comps.c2.psi,
            time,
            &mut h_psi,
        );
        let second = compute_residual(
            &self.comps.c2.psi,
            &mut h_psi,
            self.grid.x.spacing,
        );
        (first, second)
    }
}
