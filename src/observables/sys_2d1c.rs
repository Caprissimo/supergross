use std::fmt;

use ndarray::Zip;

use super::helpers::{ComponentPositionEnergy, compute_residual};
use super::two_dimensions::{self, MomentumQuantities, PositionMoments};
use crate::condensate::Condensate;
use crate::numerics::{component_norm_sqr, integrate_map};
use crate::system::System2D1C;

#[derive(Debug, Clone, Copy)]
pub struct Observables2D1C {
    pub kinetic_energy: f64,
    pub trap_energy: f64,
    pub interaction_energy: f64,
    pub total_energy: f64,
    pub chemical_potential: f64,
    pub position_axes: (f64, f64),
    pub position_sqr_axes: (f64, f64),
    pub position_sqr: f64,
    pub momentum_axes: (f64, f64),
    pub momentum_sqr_axes: (f64, f64),
    pub momentum_sqr: f64,
    pub norm_sqr: f64,
    pub residual: f64,
}

impl fmt::Display for Observables2D1C {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Value {
            Scalar(f64),
            Pair((f64, f64)),
        }

        let decimals = f.precision().unwrap_or(6);
        let entries = [
            ("Kinetic energy:", Value::Scalar(self.kinetic_energy)),
            ("Trap energy:", Value::Scalar(self.trap_energy)),
            (
                "Interaction energy:",
                Value::Scalar(self.interaction_energy),
            ),
            ("Total energy:", Value::Scalar(self.total_energy)),
            (
                "Chemical potential:",
                Value::Scalar(self.chemical_potential),
            ),
            ("Position axes:", Value::Pair(self.position_axes)),
            (
                "Position squared axes:",
                Value::Pair(self.position_sqr_axes),
            ),
            ("Position squared:", Value::Scalar(self.position_sqr)),
            ("Momentum axes:", Value::Pair(self.momentum_axes)),
            (
                "Momentum squared axes:",
                Value::Pair(self.momentum_sqr_axes),
            ),
            ("Momentum squared:", Value::Scalar(self.momentum_sqr)),
            ("Norm squared:", Value::Scalar(self.norm_sqr)),
            ("Residual:", Value::Scalar(self.residual)),
        ];
        let signed = |value: f64| {
            if value.is_sign_negative() {
                format!("{value:.decimals$e}")
            } else {
                format!(" {value:.decimals$e}")
            }
        };
        let first_width = entries
            .iter()
            .filter_map(|(_, value)| match value {
                Value::Pair((x, _)) => Some(signed(*x).len()),
                Value::Scalar(_) => None,
            })
            .max()
            .unwrap_or(0);

        for (index, (label, value)) in entries.iter().enumerate() {
            if index > 0 {
                writeln!(f)?;
            }
            write!(f, "{label:<29}")?;
            match value {
                Value::Scalar(value) => {
                    write!(f, " {}", signed(*value))?;
                }
                Value::Pair((x, y)) => {
                    write!(
                        f,
                        "({:<first_width$}, {})",
                        signed(*x),
                        signed(*y)
                    )?;
                }
            }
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

impl Condensate<System2D1C> {
    pub fn observables(&self, time: f64) -> Observables2D1C {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr);
        let total_energy = kinetic_energy
            + position.component_energy.trap
            + position.interaction_energy;
        let chemical_potential = (kinetic_energy
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr;
        let position_norm = position.moments.norm_sqr;
        let momentum_norm = momentum.norm_sqr;
        let residual = self.residual(time);

        Observables2D1C {
            kinetic_energy,
            trap_energy: position.component_energy.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            chemical_potential,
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
        }
    }

    pub fn kinetic_energy(&self) -> f64 {
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
    }

    pub fn trap_energy(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdy, |(i, j), psi_ij| {
            (self.comps.c1.v_ext)(
                (self.grid.x.pos[i], self.grid.y.pos[j]),
                time,
            ) * psi_ij.norm_sqr()
        })
    }

    pub fn interaction_energy(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdy, |_, psi_ij| {
            (self.comps.e_int)(psi_ij.norm_sqr(), time)
        })
    }

    pub fn interaction_potential_integral(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdy, |_, psi_ij| {
            (self.comps.c1.v_int)(psi_ij.norm_sqr(), time) * psi_ij.norm_sqr()
        })
    }

    pub fn total_energy(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
            + position.component_energy.trap
            + position.interaction_energy
    }

    pub fn chemical_potential(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        (0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr
    }

    pub fn position_axes(&self) -> (f64, f64) {
        let moments =
            two_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (moments.x / moments.norm_sqr, moments.y / moments.norm_sqr)
    }

    pub fn position_sqr_axes(&self) -> (f64, f64) {
        let moments =
            two_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (
            moments.x_sqr / moments.norm_sqr,
            moments.y_sqr / moments.norm_sqr,
        )
    }

    pub fn position_sqr(&self) -> f64 {
        let moments =
            two_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (moments.x_sqr + moments.y_sqr) / moments.norm_sqr
    }

    pub fn momentum_axes(&self) -> (f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
        )
    }

    pub fn momentum_sqr_axes(&self) -> (f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
        )
    }

    pub fn momentum_sqr(&self) -> f64 {
        let momentum = self.momentum_quantities();
        (momentum.px_sqr + momentum.py_sqr) / momentum.norm_sqr
    }

    pub fn norm_sqr(&self) -> f64 {
        component_norm_sqr(&self.comps.c1.psi, self.grid.dxdy)
    }

    pub fn residual(&self, time: f64) -> f64 {
        let mut h_psi = self.comps.workspace.lock().unwrap();
        self.apply_gpe_operator_into(&self.comps.c1.psi, time, &mut h_psi);
        compute_residual(&self.comps.c1.psi, &mut h_psi, self.grid.dxdy)
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::indexed(&self.comps.c1.psi).par_fold(
            PositionQuantities::default,
            |mut quantities, (i, j), psi_ij| {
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
            |mut left, right| {
                left.component_energy.merge(right.component_energy);
                left.interaction_energy += right.interaction_energy;
                left.moments.merge(right.moments);

                left
            },
        );

        quantities.component_energy.scale(self.grid.dxdy);
        quantities.interaction_energy *= self.grid.dxdy;
        quantities.moments.scale(self.grid.dxdy);

        quantities
    }

    fn momentum_quantities(&self) -> MomentumQuantities {
        let mut psi_p = self.comps.workspace.lock().unwrap();
        two_dimensions::momentum_quantities(
            &self.comps.c1.psi,
            &mut psi_p,
            &self.grid,
        )
    }
}
