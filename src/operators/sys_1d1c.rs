use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    pub(crate) fn apply_gpe_operator_into(
        &self,
        psi: &Array1<Complex<f64>>,
        time: f64,
        h_psi: &mut Array1<Complex<f64>>,
    ) {
        ndfft_par(psi, h_psi, &self.grid.x.fft, 0);

        Zip::from(h_psi.view_mut())
            .and(&self.grid.x.mom)
            .par_for_each(|h_psi_i, &px| {
                *h_psi_i *= 0.5 * self.comps.c1.mass_inv * px * px;
            });

        ndifft_inplace_par(&mut *h_psi, &self.grid.x.fft, 0);

        Zip::from(h_psi.view_mut())
            .and(psi)
            .and(&self.grid.x.pos)
            .par_for_each(|h_psi_i, &psi_i, &x| {
                let density = psi_i.norm_sqr();
                let potential = (self.comps.c1.v_ext)(x, time)
                    + (self.comps.c1.v_int)(density, time);

                *h_psi_i += potential * psi_i;
            });
    }
}
