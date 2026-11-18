use super::build_kinetic_operator_2d;

use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        operator_c1: (&mut Array1<f64>, &mut Array1<f64>),
        operator_c2: (&mut Array1<f64>, &mut Array1<f64>),
        step: f64,
    ) {
        build_kinetic_operator_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            operator_c1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            operator_c2,
            step,
            self.comps.c2.mass_inv,
        );
    }

    pub(crate) fn apply_gp_operator_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) {
        let omega = self.frame.as_ref().map(|frame| (frame.omega)(time));
        let (selected, other) = match component {
            ComponentId::First => (&mut self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&mut self.comps.c2, &self.comps.c1),
        };
        let h_psi = &mut self.comps.workspace;

        if let Some(omega) = omega {
            ndfft_par(&selected.psi, h_psi, &self.grid.x.fft, 0);
            Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j), h_psi_ij| {
                *h_psi_ij *= 0.5
                    * selected.mass_inv
                    * self.grid.x.mom[i]
                    * self.grid.x.mom[i]
                    + omega * self.grid.y.pos[j] * self.grid.x.mom[i];
            });
            ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);

            ndfft_inplace_par(h_psi, &self.grid.y.fft, 1);
            ndfft_inplace_par(&mut selected.psi, &self.grid.y.fft, 1);
            Zip::indexed(h_psi.view_mut())
                .and(&selected.psi)
                .par_for_each(|(i, j), h_psi_ij, &psi_ij| {
                    *h_psi_ij += (0.5
                        * selected.mass_inv
                        * self.grid.y.mom[j]
                        * self.grid.y.mom[j]
                        - omega * self.grid.x.pos[i] * self.grid.y.mom[j])
                        * psi_ij;
                });
            ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);
            ndifft_inplace_par(&mut selected.psi, &self.grid.y.fft, 1);
        } else {
            ndfft_par(&selected.psi, h_psi, &self.grid.y.fft, 1);
            ndfft_inplace_par(h_psi, &self.grid.x.fft, 0);

            Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j), h_psi_ij| {
                *h_psi_ij *= 0.5
                    * selected.mass_inv
                    * (self.grid.x.mom[i] * self.grid.x.mom[i]
                        + self.grid.y.mom[j] * self.grid.y.mom[j]);
            });

            ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);
            ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);
        }

        let psi = &selected.psi;
        Zip::indexed(h_psi.view_mut())
            .and(psi)
            .and(&other.psi)
            .par_for_each(|(i, j), h_psi_ij, &psi_ij, other_ij| {
                let selected_density = psi_ij.norm_sqr();
                let other_density = other_ij.norm_sqr();
                let densities = match component {
                    ComponentId::First => (selected_density, other_density),
                    ComponentId::Second => (other_density, selected_density),
                };
                let potential = (selected.v_ext)(
                    (self.grid.x.pos[i], self.grid.y.pos[j]),
                    time,
                ) + (selected.v_int)(densities, time);

                *h_psi_ij += potential * psi_ij;
            });
    }
}
