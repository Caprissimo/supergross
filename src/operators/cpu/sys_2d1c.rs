use ndarray::{Array2, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    pub(crate) fn apply_gpe_operator_into(
        &self,
        psi: &Array2<Complex<f64>>,
        h_psi: &mut Array2<Complex<f64>>,
        time: f64,
    ) {
        ndfft_par(psi, h_psi, &self.grid.y.fft, 1);
        ndfft_inplace_par(h_psi, &self.grid.x.fft, 0);

        Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j), h_psi_ij| {
            let px = self.grid.x.mom[i];
            let py = self.grid.y.mom[j];
            *h_psi_ij *= 0.5 * self.comps.c1.mass_inv * (px * px + py * py);
        });

        ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);
        ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);

        Zip::indexed(h_psi.view_mut()).and(psi).par_for_each(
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
