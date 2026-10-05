use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn apply_gpe_operator(
        &self,
        psi: &Array1<Complex<f64>>,
        time: f64,
    ) -> Array1<Complex<f64>> {
        let mut h_psi = psi.clone();

        ndfft_inplace_par(&mut h_psi, &self.grid.fftx, 0);

        Zip::from(&mut h_psi).and(&self.grid.px).par_for_each(
            |h_psi_i, &px| {
                *h_psi_i *= 0.5 * self.comps.mass_inv * px * px;
            },
        );

        ndifft_inplace_par(&mut h_psi, &self.grid.fftx, 0);

        Zip::from(&mut h_psi)
            .and(psi)
            .and(&self.grid.x)
            .par_for_each(|h_psi_i, &psi_i, &x| {
                let density = psi_i.norm_sqr();
                let potential = (self.comps.v_ext)(x, time)
                    + (self.comps.v_int)(density, time);

                *h_psi_i += potential * psi_i;
            });

        h_psi
    }
}
