use super::{build_kinetic_operator_2d, build_kinetic_operator_complex_2d};

use ndarray::{Array1, Zip};
use num_complex::Complex;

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

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        operator: (&mut Array1<Complex<f64>>, &mut Array1<Complex<f64>>),
        step: f64,
    ) {
        build_kinetic_operator_complex_2d(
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
            super::two_dimensions::apply_rotating_operator(
                &mut self.comps.c1.psi,
                &mut self.comps.workspace,
                &self.grid,
                self.comps.c1.mass_inv,
                omega,
            );
        } else {
            super::two_dimensions::apply_kinetic_operator(
                &self.comps.c1.psi,
                &mut self.comps.workspace,
                &self.grid,
                self.comps.c1.mass_inv,
            );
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
