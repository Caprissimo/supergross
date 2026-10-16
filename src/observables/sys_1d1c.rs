use std::fmt;

use ndarray::Zip;

use super::helpers::{ComponentPositionEnergy, compute_residual};
use super::one_dimension::{self, MomentumQuantities, PositionMoments};
use crate::condensate::Condensate;
use crate::numerics::{component_norm_sqr, integrate_map};
use crate::system::System1D1C;

#[derive(Debug, Clone, Copy)]
pub struct Observables1D1C {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub interaction_energy: f64,
    pub total_energy: f64,
    pub chemical_potential: f64,
    pub position: f64,
    pub position_sqr: f64,
    pub momentum: f64,
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
}

impl fmt::Display for Observables1D1C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision().unwrap_or(6);
        let entries = [
            ("Kinetic energy:", self.kinetic_energy),
            ("Trap energy:", self.trap_energy),
            ("Interaction energy:", self.interaction_energy),
            ("Total energy:", self.total_energy),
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

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component_energy: ComponentPositionEnergy,
    interaction_energy: f64,
    moments: PositionMoments,
}

impl Condensate<System1D1C> {
    pub fn observables(&self, time: f64) -> Observables1D1C {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral;
        let total_energy = kinetic_energy
            + position.component_energy.trap
            + position.interaction_energy;
        let chemical_potential = (kinetic_energy
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr;
        let residual = self.residual(time);

        Observables1D1C {
            kinetic_energy,
            trap_energy: position.component_energy.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            chemical_potential,
            position: position.moments.x / position.moments.norm_sqr,
            position_sqr: position.moments.x_sqr / position.moments.norm_sqr,
            momentum: momentum.momentum_integral / momentum.norm_sqr,
            momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
            norm_sqr: position.moments.norm_sqr,
            residual,
        }
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.comps.c1.mass_inv
            * self.momentum_quantities().momentum_sqr_integral
    }

    pub fn trap_energy(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |i, psi_i| {
            (self.comps.c1.v_ext)(self.grid.x.pos[i], time) * psi_i.norm_sqr()
        })
    }

    pub fn interaction_energy(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |_, psi_i| {
            (self.comps.e_int)(psi_i.norm_sqr(), time)
        })
    }

    pub fn interaction_potential_integral(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |_, psi_i| {
            (self.comps.c1.v_int)(psi_i.norm_sqr(), time) * psi_i.norm_sqr()
        })
    }

    pub fn total_energy(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
            + position.component_energy.trap
            + position.interaction_energy
    }

    pub fn chemical_potential(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        (0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr
    }

    pub fn position(&self) -> f64 {
        let moments =
            one_dimension::position_moments(&self.comps.c1.psi, &self.grid);
        moments.x / moments.norm_sqr
    }

    pub fn position_sqr(&self) -> f64 {
        let moments =
            one_dimension::position_moments(&self.comps.c1.psi, &self.grid);
        moments.x_sqr / moments.norm_sqr
    }

    pub fn momentum(&self) -> f64 {
        let quantities = self.momentum_quantities();
        quantities.momentum_integral / quantities.norm_sqr
    }

    pub fn momentum_sqr(&self) -> f64 {
        let quantities = self.momentum_quantities();
        quantities.momentum_sqr_integral / quantities.norm_sqr
    }

    pub fn norm_sqr(&self) -> f64 {
        component_norm_sqr(&self.comps.c1.psi, self.grid.x.spacing)
    }

    pub fn residual(&self, time: f64) -> f64 {
        let mut h_psi = self.comps.workspace.lock().unwrap();
        self.apply_gpe_operator_into(&self.comps.c1.psi, time, &mut h_psi);
        compute_residual(&self.comps.c1.psi, &mut h_psi, self.grid.x.spacing)
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::from(&self.comps.c1.psi)
            .and(&self.grid.x.pos)
            .par_fold(
                PositionQuantities::default,
                |mut quantities, psi_i, &x| {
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
                |mut left, right| {
                    left.component_energy.merge(right.component_energy);
                    left.interaction_energy += right.interaction_energy;
                    left.moments.merge(right.moments);

                    left
                },
            );

        quantities.component_energy.scale(self.grid.x.spacing);
        quantities.interaction_energy *= self.grid.x.spacing;
        quantities.moments.scale(self.grid.x.spacing);

        quantities
    }

    fn momentum_quantities(&self) -> MomentumQuantities {
        let mut psi_p = self.comps.workspace.lock().unwrap();
        one_dimension::momentum_quantities(
            &self.comps.c1.psi,
            &mut psi_p,
            &self.grid,
        )
    }
}
