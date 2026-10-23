use ndarray::{Array3, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn apply_gpe_operator_into(
        &self,
        psi: &Array3<Complex<f64>>,
        h_psi: &mut Array3<Complex<f64>>,
        time: f64,
    ) {
        ndfft_par(psi, h_psi, &self.grid.z.fft, 2);
        ndfft_inplace_par(h_psi, &self.grid.y.fft, 1);
        ndfft_inplace_par(h_psi, &self.grid.x.fft, 0);

        Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j, k), h_psi_ijk| {
            let px = self.grid.x.mom[i];
            let py = self.grid.y.mom[j];
            let pz = self.grid.z.mom[k];
            *h_psi_ijk *=
                0.5 * self.comps.c1.mass_inv * (px * px + py * py + pz * pz);
        });

        ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);
        ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);
        ndifft_inplace_par(h_psi, &self.grid.z.fft, 2);

        Zip::indexed(h_psi.view_mut()).and(psi).par_for_each(
            |(i, j, k), h_psi_ijk, &psi_ijk| {
                let density = psi_ijk.norm_sqr();
                let potential = (self.comps.c1.v_ext)(
                    (
                        self.grid.x.pos[i],
                        self.grid.y.pos[j],
                        self.grid.z.pos[k],
                    ),
                    time,
                ) + (self.comps.c1.v_int)(density, time);

                *h_psi_ijk += potential * psi_ijk;
            },
        );
    }
}
