use std::fmt;

use ndarray::Zip;
use ndrustfft::{ndfft_inplace_par, ndfft_par};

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
    pub position_components: (f64, f64),
    pub position_sqr_components: (f64, f64),
    pub position_sqr: f64,
    pub momentum_components: (f64, f64),
    pub momentum_sqr_components: (f64, f64),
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
            (
                "Position components:",
                Value::Pair(self.position_components),
            ),
            (
                "Position squared components:",
                Value::Pair(self.position_sqr_components),
            ),
            ("Position squared:", Value::Scalar(self.position_sqr)),
            (
                "Momentum components:",
                Value::Pair(self.momentum_components),
            ),
            (
                "Momentum squared components:",
                Value::Pair(self.momentum_sqr_components),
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
    trap_energy: f64,
    interaction_energy: f64,
    interaction_potential_integral: f64,
    moments: PositionMoments,
}

#[derive(Debug, Default, Clone, Copy)]
struct PositionMoments {
    x: f64,
    y: f64,
    x_sqr: f64,
    y_sqr: f64,
    norm_sqr: f64,
}

impl PositionMoments {
    fn add(&mut self, x: f64, y: f64, density: f64) {
        self.x += x * density;
        self.y += y * density;
        self.x_sqr += x * x * density;
        self.y_sqr += y * y * density;
        self.norm_sqr += density;
    }

    fn merge(&mut self, other: Self) {
        self.x += other.x;
        self.y += other.y;
        self.x_sqr += other.x_sqr;
        self.y_sqr += other.y_sqr;
        self.norm_sqr += other.norm_sqr;
    }

    fn scale(&mut self, weight: f64) {
        self.x *= weight;
        self.y *= weight;
        self.x_sqr *= weight;
        self.y_sqr *= weight;
        self.norm_sqr *= weight;
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct MomentumQuantities {
    px: f64,
    py: f64,
    px_sqr: f64,
    py_sqr: f64,
    norm_sqr: f64,
}

impl Condensate<System2D1C> {
    pub fn observables(&self, time: f64) -> Observables2D1C {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr);
        let total_energy =
            kinetic_energy + position.trap_energy + position.interaction_energy;
        let chemical_potential = (kinetic_energy
            + position.trap_energy
            + position.interaction_potential_integral)
            / position.moments.norm_sqr;
        let position_norm = position.moments.norm_sqr;
        let momentum_norm = momentum.norm_sqr;
        let residual = self.residual(time);

        Observables2D1C {
            kinetic_energy,
            trap_energy: position.trap_energy,
            interaction_energy: position.interaction_energy,
            total_energy,
            chemical_potential,
            position_components: (
                position.moments.x / position_norm,
                position.moments.y / position_norm,
            ),
            position_sqr_components: (
                position.moments.x_sqr / position_norm,
                position.moments.y_sqr / position_norm,
            ),
            position_sqr: (position.moments.x_sqr + position.moments.y_sqr)
                / position_norm,
            momentum_components: (
                momentum.px / momentum_norm,
                momentum.py / momentum_norm,
            ),
            momentum_sqr_components: (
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
            + position.trap_energy
            + position.interaction_energy
    }

    pub fn chemical_potential(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        (0.5 * self.comps.c1.mass_inv * (momentum.px_sqr + momentum.py_sqr)
            + position.trap_energy
            + position.interaction_potential_integral)
            / position.moments.norm_sqr
    }

    pub fn position_components(&self) -> (f64, f64) {
        let moments = self.position_moments();
        (moments.x / moments.norm_sqr, moments.y / moments.norm_sqr)
    }

    pub fn position_sqr_components(&self) -> (f64, f64) {
        let moments = self.position_moments();
        (
            moments.x_sqr / moments.norm_sqr,
            moments.y_sqr / moments.norm_sqr,
        )
    }

    pub fn position_sqr(&self) -> f64 {
        let moments = self.position_moments();
        (moments.x_sqr + moments.y_sqr) / moments.norm_sqr
    }

    pub fn momentum_components(&self) -> (f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
        )
    }

    pub fn momentum_sqr_components(&self) -> (f64, f64) {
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
        let psi_norm_sqr =
            component_norm_sqr(&self.comps.c1.psi, self.grid.dxdy);

        let chemical_potential = integrate_map(
            &self.comps.c1.psi,
            self.grid.dxdy,
            |(i, j), psi_ij| (psi_ij.conj() * h_psi[(i, j)]).re,
        ) / psi_norm_sqr;

        let h_psi_norm_sqr = component_norm_sqr(&h_psi, self.grid.dxdy);

        Zip::from(h_psi.view_mut())
            .and(&self.comps.c1.psi)
            .par_for_each(|h_psi_ij, &psi_ij| {
                *h_psi_ij -= chemical_potential * psi_ij;
            });

        let residual_norm_sqr = component_norm_sqr(&h_psi, self.grid.dxdy);

        if h_psi_norm_sqr == 0.0 {
            0.0
        } else {
            (residual_norm_sqr / h_psi_norm_sqr).sqrt()
        }
    }

    fn position_moments(&self) -> PositionMoments {
        let mut moments = Zip::indexed(&self.comps.c1.psi).par_fold(
            PositionMoments::default,
            |mut moments, (i, j), psi_ij| {
                moments.add(
                    self.grid.x.pos[i],
                    self.grid.y.pos[j],
                    psi_ij.norm_sqr(),
                );

                moments
            },
            |mut left, right| {
                left.merge(right);

                left
            },
        );
        moments.scale(self.grid.dxdy);

        moments
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::indexed(&self.comps.c1.psi).par_fold(
            PositionQuantities::default,
            |mut quantities, (i, j), psi_ij| {
                let density = psi_ij.norm_sqr();
                let x = self.grid.x.pos[i];
                let y = self.grid.y.pos[j];

                quantities.trap_energy +=
                    (self.comps.c1.v_ext)((x, y), time) * density;
                quantities.interaction_energy +=
                    (self.comps.e_int)(density, time);
                quantities.interaction_potential_integral +=
                    (self.comps.c1.v_int)(density, time) * density;
                quantities.moments.add(x, y, density);

                quantities
            },
            |mut left, right| {
                left.trap_energy += right.trap_energy;
                left.interaction_energy += right.interaction_energy;
                left.interaction_potential_integral +=
                    right.interaction_potential_integral;
                left.moments.merge(right.moments);

                left
            },
        );

        quantities.trap_energy *= self.grid.dxdy;
        quantities.interaction_energy *= self.grid.dxdy;
        quantities.interaction_potential_integral *= self.grid.dxdy;
        quantities.moments.scale(self.grid.dxdy);

        quantities
    }

    fn momentum_quantities(&self) -> MomentumQuantities {
        let mut psi_p = self.comps.workspace.lock().unwrap();
        ndfft_par(&self.comps.c1.psi, &mut *psi_p, &self.grid.y.fft, 1);
        ndfft_inplace_par(&mut *psi_p, &self.grid.x.fft, 0);

        let mut quantities = Zip::indexed(&*psi_p).par_fold(
            MomentumQuantities::default,
            |mut quantities, (i, j), psi_p_ij| {
                let px = self.grid.x.mom[i];
                let py = self.grid.y.mom[j];
                let density = psi_p_ij.norm_sqr();
                quantities.px += px * density;
                quantities.py += py * density;
                quantities.px_sqr += px * px * density;
                quantities.py_sqr += py * py * density;
                quantities.norm_sqr += density;

                quantities
            },
            |mut left, right| {
                left.px += right.px;
                left.py += right.py;
                left.px_sqr += right.px_sqr;
                left.py_sqr += right.py_sqr;
                left.norm_sqr += right.norm_sqr;

                left
            },
        );

        let weight = self.grid.dxdy / (self.grid.x.n * self.grid.y.n) as f64;
        quantities.px *= weight;
        quantities.py *= weight;
        quantities.px_sqr *= weight;
        quantities.py_sqr *= weight;
        quantities.norm_sqr *= weight;

        quantities
    }
}
