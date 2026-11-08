use super::build_kinetic_operator_2d;

use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};

use crate::condensate::Condensate;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        operator: (&mut Array1<f64>, &mut Array1<f64>),
        step: f64,
    ) {
        build_kinetic_operator_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            operator,
            step,
            self.comps.c1.mass_inv,
        );
    }

    pub(crate) fn apply_gp_operator(&mut self, time: f64) {
        let psi = &mut self.comps.c1.psi;
        let h_psi = &mut self.comps.workspace;

        if let Some(frame) = &self.frame {
            let omega_z = (frame.omega_z)(time);

            ndfft_par(&*psi, h_psi, &self.grid.x.fft, 0);
            Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j), h_psi_ij| {
                let px = self.grid.x.mom[i];
                *h_psi_ij *= 0.5 * self.comps.c1.mass_inv * px * px
                    + omega_z * self.grid.y.pos[j] * px;
            });
            ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);

            ndfft_inplace_par(h_psi, &self.grid.y.fft, 1);
            ndfft_inplace_par(psi, &self.grid.y.fft, 1);
            Zip::indexed(h_psi.view_mut()).and(&*psi).par_for_each(
                |(i, j), h_psi_ij, &psi_ij| {
                    let py = self.grid.y.mom[j];
                    let b = 0.5 * self.comps.c1.mass_inv * py * py
                        - omega_z * self.grid.x.pos[i] * py;
                    *h_psi_ij += b * psi_ij;
                },
            );
            ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);
            ndifft_inplace_par(psi, &self.grid.y.fft, 1);
        } else {
            ndfft_par(&*psi, h_psi, &self.grid.y.fft, 1);
            ndfft_inplace_par(h_psi, &self.grid.x.fft, 0);

            Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j), h_psi_ij| {
                let px = self.grid.x.mom[i];
                let py = self.grid.y.mom[j];
                *h_psi_ij *= 0.5 * self.comps.c1.mass_inv * (px * px + py * py);
            });

            ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);
            ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);
        }

        Zip::indexed(h_psi.view_mut()).and(&*psi).par_for_each(
            |(i, j), h_psi_ij, &psi_ij| {
                let density = psi_ij.norm_sqr();
                let potential = (self.comps.c1.v_ext)(
                    (self.grid.x.pos[i], self.grid.y.pos[j]),
                    time,
                ) + (self.comps.c1.v_int)(density, time);

                *h_psi_ij += potential * psi_ij;
            },
        );
    }
}
