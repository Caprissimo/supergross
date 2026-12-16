use super::{build_kinetic_operator_1d, build_kinetic_operator_complex_1d};
use ndarray::parallel::prelude::*;

use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        op1: &mut Array1<f64>,
        op2: &mut Array1<f64>,
        step: f64,
        velocity: f64,
    ) {
        build_kinetic_operator_1d(
            &self.grid.x.mom,
            op1,
            step,
            self.comps.c1.mass_inv,
            velocity,
        );

        build_kinetic_operator_1d(
            &self.grid.x.mom,
            op2,
            step,
            self.comps.c2.mass_inv,
            velocity,
        );
    }

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        op1: &mut Array1<Complex<f64>>,
        op2: &mut Array1<Complex<f64>>,
        step: f64,
        velocity: f64,
    ) {
        build_kinetic_operator_complex_1d(
            &self.grid.x.mom,
            op1,
            step,
            self.comps.c1.mass_inv,
            velocity,
        );

        build_kinetic_operator_complex_1d(
            &self.grid.x.mom,
            op2,
            step,
            self.comps.c2.mass_inv,
            velocity,
        );
    }

    pub(crate) fn apply_gp_operator_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        velocity: f64,
    ) {
        let (selected, other) = match component {
            ComponentId::First => (&self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&self.comps.c2, &self.comps.c1),
        };

        ndfft_par(&selected.psi, &mut self.workspace.cpu1, &self.grid.x.fft, 0);

        Zip::from(self.workspace.cpu1.view_mut())
            .and(&self.grid.x.mom)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(h_psi_i, &px)| {
                *h_psi_i *= 0.5 * selected.mass_inv * px * px - velocity * px;
            });

        ndifft_inplace_par(&mut self.workspace.cpu1, &self.grid.x.fft, 0);

        Zip::from(self.workspace.cpu1.view_mut())
            .and(&selected.psi)
            .and(&other.psi)
            .and(&self.grid.x.pos)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|(h_psi_i, &psi_i, other_i, &x)| {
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
