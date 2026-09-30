use ndrustfft::ndfft_inplace_par;

use crate::condensate::Condensate;
use crate::numerics::integrate_map;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub fn kinetic_energy(&self) -> f64 {
        // TODO: Replace with persistent workspace OR ifft
        let mut psi_p = self.comps.psi.clone();
        ndfft_inplace_par(&mut psi_p, &self.grid.fftx, 0);

        let weight = self.grid.dx / self.grid.nx as f64;
        let mass_inv = 1.0 / self.comps.mass;

        0.5 * mass_inv * integrate_map(&psi_p, weight, |i, psi_p_i| {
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
}
