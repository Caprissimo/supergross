use super::{build_kinetic_operator_1d, build_kinetic_operator_complex_1d};
use ndarray::parallel::prelude::*;

use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        op: &mut Array1<f64>,
        step: f64,
        velocity: f64,
    ) {
        build_kinetic_operator_1d(
            &self.grid.x.mom,
            op,
            step,
            self.comps.c1.mass_inv,
            velocity,
        );
    }

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        op: &mut Array1<Complex<f64>>,
        step: f64,
        velocity: f64,
    ) {
        build_kinetic_operator_complex_1d(
            &self.grid.x.mom,
            op,
            step,
            self.comps.c1.mass_inv,
            velocity,
        );
    }

    pub(crate) fn apply_gp_operator_cpu(&mut self, time: f64, velocity: f64) {
        let psi = &self.comps.c1.psi;
        let h_psi = &mut self.workspace.cpu1;

        ndfft_par(psi, h_psi, &self.grid.x.fft, 0);

        Zip::from(h_psi.view_mut())
            .and(&self.grid.x.mom)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(h_psi_i, &px)| {
                *h_psi_i *=
                    0.5 * self.comps.c1.mass_inv * px * px - velocity * px;
            });

        ndifft_inplace_par(&mut *h_psi, &self.grid.x.fft, 0);

        Zip::from(h_psi.view_mut())
            .and(psi)
            .and(&self.grid.x.pos)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(h_psi_i, &psi_i, &x)| {
                let density = psi_i.norm_sqr();
                let potential = (self.comps.c1.v_ext)(x, time)
                    + (self.comps.c1.v_int)(density, time);

                *h_psi_i += potential * psi_i;
            });
    }
}
