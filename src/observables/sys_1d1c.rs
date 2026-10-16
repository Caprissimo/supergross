use std::fmt;

use ndarray::Zip;
use ndrustfft::ndfft_par;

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
    trap_energy: f64,
    interaction_energy: f64,
    interaction_potential_integral: f64,
    position_integral: f64,
    position_sqr_integral: f64,
    norm_sqr: f64,
}

#[derive(Debug, Default, Clone, Copy)]
struct MomentumQuantities {
    momentum_integral: f64,
    momentum_sqr_integral: f64,
    norm_sqr: f64,
}

impl Condensate<System1D1C> {
    pub fn observables(&self, time: f64) -> Observables1D1C {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy =
            0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral;
        let total_energy =
            kinetic_energy + position.trap_energy + position.interaction_energy;
        let chemical_potential = (kinetic_energy
            + position.trap_energy
            + position.interaction_potential_integral)
            / position.norm_sqr;
        let residual = self.residual(time);

        Observables1D1C {
            kinetic_energy,
            trap_energy: position.trap_energy,
            interaction_energy: position.interaction_energy,
            total_energy,
            chemical_potential,
            position: position.position_integral / position.norm_sqr,
            position_sqr: position.position_sqr_integral / position.norm_sqr,
            momentum: momentum.momentum_integral / momentum.norm_sqr,
            momentum_sqr: momentum.momentum_sqr_integral / momentum.norm_sqr,
            norm_sqr: position.norm_sqr,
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
            + position.trap_energy
            + position.interaction_energy
    }

    pub fn chemical_potential(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        (0.5 * self.comps.c1.mass_inv * momentum.momentum_sqr_integral
            + position.trap_energy
            + position.interaction_potential_integral)
            / position.norm_sqr
    }

    pub fn position(&self) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |i, psi_i| {
            self.grid.x.pos[i] * psi_i.norm_sqr()
        }) / self.norm_sqr()
    }

    pub fn position_sqr(&self) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.x.spacing, |i, psi_i| {
            self.grid.x.pos[i].powi(2) * psi_i.norm_sqr()
        }) / self.norm_sqr()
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
        let psi_norm_sqr =
            component_norm_sqr(&self.comps.c1.psi, self.grid.x.spacing);

        let chemical_potential = integrate_map(
            &self.comps.c1.psi,
            self.grid.x.spacing,
            |i, psi_i| (psi_i.conj() * h_psi[i]).re,
        ) / psi_norm_sqr;

        let h_psi_norm_sqr = component_norm_sqr(&h_psi, self.grid.x.spacing);

        Zip::from(h_psi.view_mut())
            .and(&self.comps.c1.psi)
            .par_for_each(|h_psi_i, &psi_i| {
                *h_psi_i -= chemical_potential * psi_i;
            });

        let residual_norm_sqr = component_norm_sqr(&h_psi, self.grid.x.spacing);

        if h_psi_norm_sqr == 0.0 {
            0.0
        } else {
            (residual_norm_sqr / h_psi_norm_sqr).sqrt()
        }
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::from(&self.comps.c1.psi)
            .and(&self.grid.x.pos)
            .par_fold(
                PositionQuantities::default,
                |mut quantities, psi_i, &x| {
                    let density = psi_i.norm_sqr();

                    quantities.trap_energy +=
                        (self.comps.c1.v_ext)(x, time) * density;
                    quantities.interaction_energy +=
                        (self.comps.e_int)(density, time);
                    quantities.interaction_potential_integral +=
                        (self.comps.c1.v_int)(density, time) * density;
                    quantities.position_integral += x * density;
                    quantities.position_sqr_integral += x * x * density;
                    quantities.norm_sqr += density;

                    quantities
                },
                |mut left, right| {
                    left.trap_energy += right.trap_energy;
                    left.interaction_energy += right.interaction_energy;
                    left.interaction_potential_integral +=
                        right.interaction_potential_integral;
                    left.position_integral += right.position_integral;
                    left.position_sqr_integral += right.position_sqr_integral;
                    left.norm_sqr += right.norm_sqr;

                    left
                },
            );

        quantities.trap_energy *= self.grid.x.spacing;
        quantities.interaction_energy *= self.grid.x.spacing;
        quantities.interaction_potential_integral *= self.grid.x.spacing;
        quantities.position_integral *= self.grid.x.spacing;
        quantities.position_sqr_integral *= self.grid.x.spacing;
        quantities.norm_sqr *= self.grid.x.spacing;

        quantities
    }

    fn momentum_quantities(&self) -> MomentumQuantities {
        let mut psi_p = self.comps.workspace.lock().unwrap();
        ndfft_par(&self.comps.c1.psi, &mut *psi_p, &self.grid.x.fft, 0);

        let mut quantities = Zip::from(&*psi_p).and(&self.grid.x.mom).par_fold(
            MomentumQuantities::default,
            |mut quantities, psi_p_i, &p| {
                let density = psi_p_i.norm_sqr();

                quantities.momentum_integral += p * density;
                quantities.momentum_sqr_integral += p * p * density;
                quantities.norm_sqr += density;

                quantities
            },
            |mut left, right| {
                left.momentum_integral += right.momentum_integral;
                left.momentum_sqr_integral += right.momentum_sqr_integral;
                left.norm_sqr += right.norm_sqr;

                left
            },
        );

        let weight = self.grid.x.spacing / self.grid.x.n as f64;
        quantities.norm_sqr *= weight;
        quantities.momentum_integral *= weight;
        quantities.momentum_sqr_integral *= weight;

        quantities
    }
}
