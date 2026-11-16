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

    pub(crate) fn apply_gp_operator_cpu(&mut self, time: f64) {
        let omega = self
            .frame
            .as_ref()
            .map(|frame| (frame.omega)(time))
            .or_else(|| self.ground_state_effective_omega());

        if let Some(omega) = omega {
            ndfft_par(
                &self.comps.c1.psi,
                &mut self.comps.workspace,
                &self.grid.x.fft,
                0,
            );
            Zip::indexed(self.comps.workspace.view_mut()).par_for_each(
                |(i, j), h_psi_ij| {
                    *h_psi_ij *= 0.5
                        * self.comps.c1.mass_inv
                        * self.grid.x.mom[i]
                        * self.grid.x.mom[i]
                        + omega * self.grid.y.pos[j] * self.grid.x.mom[i];
                },
            );
            ndifft_inplace_par(&mut self.comps.workspace, &self.grid.x.fft, 0);

            ndfft_inplace_par(&mut self.comps.workspace, &self.grid.y.fft, 1);
            ndfft_inplace_par(&mut self.comps.c1.psi, &self.grid.y.fft, 1);
            Zip::indexed(self.comps.workspace.view_mut())
                .and(&self.comps.c1.psi)
                .par_for_each(|(i, j), h_psi_ij, &psi_ij| {
                    *h_psi_ij += (0.5
                        * self.comps.c1.mass_inv
                        * self.grid.y.mom[j]
                        * self.grid.y.mom[j]
                        - omega * self.grid.x.pos[i] * self.grid.y.mom[j])
                        * psi_ij;
                });
            ndifft_inplace_par(&mut self.comps.workspace, &self.grid.y.fft, 1);
            ndifft_inplace_par(&mut self.comps.c1.psi, &self.grid.y.fft, 1);
        } else {
            ndfft_par(
                &self.comps.c1.psi,
                &mut self.comps.workspace,
                &self.grid.y.fft,
                1,
            );
            ndfft_inplace_par(&mut self.comps.workspace, &self.grid.x.fft, 0);

            Zip::indexed(self.comps.workspace.view_mut()).par_for_each(
                |(i, j), h_psi_ij| {
                    *h_psi_ij *= 0.5
                        * self.comps.c1.mass_inv
                        * (self.grid.x.mom[i] * self.grid.x.mom[i]
                            + self.grid.y.mom[j] * self.grid.y.mom[j]);
                },
            );

            ndifft_inplace_par(&mut self.comps.workspace, &self.grid.x.fft, 0);
            ndifft_inplace_par(&mut self.comps.workspace, &self.grid.y.fft, 1);
        }

        Zip::indexed(self.comps.workspace.view_mut())
            .and(&self.comps.c1.psi)
            .par_for_each(|(i, j), h_psi_ij, &psi_ij| {
                *h_psi_ij +=
                    ((self.comps.c1.v_ext)(
                        (self.grid.x.pos[i], self.grid.y.pos[j]),
                        time,
                    ) + (self.comps.c1.v_int)(psi_ij.norm_sqr(), time))
                        * psi_ij;
            });
    }
}
