use ndarray::Zip;
use ndrustfft::ndfft_inplace_par;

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
    pub norm_sqr: f64,
    pub residual: f64,
}

impl Condensate<System1D1C> {
    pub fn observables(&self, time: f64) -> Observables1D1C {
        // TODO: Join position integrals for efficiency?
        let kinetic_energy = self.kinetic_energy();
        let trap_energy = self.trap_energy(time);
        let interaction_energy = self.interaction_energy(time);
        let total_energy = kinetic_energy + trap_energy + interaction_energy;
        let norm_sqr = self.norm_sqr();
        let chemical_potential = (kinetic_energy
            + trap_energy
            + self.interaction_potential_integral(time))
            / norm_sqr;
        let residual = self.residual(time);

        Observables1D1C {
            kinetic_energy,
            trap_energy,
            interaction_energy,
            total_energy,
            chemical_potential,
            norm_sqr,
            residual,
        }
    }

    pub fn kinetic_energy(&self) -> f64 {
        // TODO: Replace with persistent workspace OR ifft
        let mut psi_p = self.comps.psi.clone();
        ndfft_inplace_par(&mut psi_p, &self.grid.fftx, 0);

        let weight = self.grid.dx / self.grid.nx as f64;

        0.5 / self.comps.mass
            * integrate_map(&psi_p, weight, |i, psi_p_i| {
                self.grid.px[i].powi(2) * psi_p_i.norm_sqr()
            })
    }

    pub fn trap_energy(&self, time: f64) -> f64 {
        integrate_map(&self.comps.psi, self.grid.dx, |i, psi_i| {
            (self.comps.v_ext)(self.grid.x[i], time) * psi_i.norm_sqr()
        })
    }

    pub fn interaction_energy(&self, time: f64) -> f64 {
        integrate_map(&self.comps.psi, self.grid.dx, |_, psi_i| {
            (self.comps.e_int)(psi_i.norm_sqr(), time)
        })
    }

    pub fn interaction_potential_integral(&self, time: f64) -> f64 {
        integrate_map(&self.comps.psi, self.grid.dx, |_, psi_i| {
            (self.comps.v_int)(psi_i.norm_sqr(), time) * psi_i.norm_sqr()
        })
    }

    pub fn total_energy(&self, time: f64) -> f64 {
        let kinetic_energy = self.kinetic_energy();
        let trap_energy = self.trap_energy(time);
        let interaction_energy = self.interaction_energy(time);
        kinetic_energy + trap_energy + interaction_energy
    }

    pub fn chemical_potential(&self, time: f64) -> f64 {
        (self.kinetic_energy()
            + self.trap_energy(time)
            + self.interaction_potential_integral(time))
            / self.norm_sqr()
    }

    pub fn norm_sqr(&self) -> f64 {
        component_norm_sqr(&self.comps.psi, self.grid.dx)
    }

    pub fn residual(&self, time: f64) -> f64 {
        let mut h_psi = self.apply_gpe_operator(&self.comps.psi, time);
        let psi_norm_sqr = component_norm_sqr(&self.comps.psi, self.grid.dx);

        // TODO: Proper error handling for zero norm?

        let chemical_potential =
            integrate_map(&self.comps.psi, self.grid.dx, |i, psi_i| {
                (psi_i.conj() * h_psi[i]).re
            }) / psi_norm_sqr;

        let h_psi_norm_sqr = component_norm_sqr(&h_psi, self.grid.dx);

        Zip::from(&mut h_psi).and(&self.comps.psi).par_for_each(
            |h_psi_i, &psi_i| {
                *h_psi_i -= chemical_potential * psi_i;
            },
        );

        let residual_norm_sqr = component_norm_sqr(&h_psi, self.grid.dx);

        if h_psi_norm_sqr == 0.0 {
            0.0
        } else {
            (residual_norm_sqr / h_psi_norm_sqr).sqrt()
        }
    }
}
