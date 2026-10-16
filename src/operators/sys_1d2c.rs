use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    pub(crate) fn apply_gpe_operator_into(
        &self,
        component: ComponentId,
        psi: &Array1<Complex<f64>>,
        time: f64,
        h_psi: &mut Array1<Complex<f64>>,
    ) {
        let (selected, other) = match component {
            ComponentId::First => (&self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&self.comps.c2, &self.comps.c1),
        };

        ndfft_par(psi, h_psi, &self.grid.x.fft, 0);

        Zip::from(h_psi.view_mut())
            .and(&self.grid.x.mom)
            .par_for_each(|h_psi_i, &px| {
                *h_psi_i *= 0.5 * selected.mass_inv * px * px;
            });

        ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);

        Zip::from(h_psi.view_mut())
            .and(psi)
            .and(&other.psi)
            .and(&self.grid.x.pos)
            .par_for_each(|h_psi_i, &psi_i, other_i, &x| {
                let selected_density = psi_i.norm_sqr();
                let other_density = other_i.norm_sqr();
                let densities = match component {
                    ComponentId::First => (selected_density, other_density),
                    ComponentId::Second => (other_density, selected_density),
                };
                let potential = (selected.v_ext)(x, time)
                    + (selected.v_int)(densities, time);

                *h_psi_i += potential * psi_i;
            });
    }
}
