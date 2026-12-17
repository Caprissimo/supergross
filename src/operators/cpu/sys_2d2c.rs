use super::rotation::{
    build_rotating_operator_2d, build_rotating_operator_complex_2d,
};
use super::two_dimensions::{apply_kinetic_operator, apply_rotating_operator};
use super::{build_kinetic_operator_2d, build_kinetic_operator_complex_2d};
use ndarray::parallel::prelude::*;

use ndarray::{Array1, Array2, Zip};
use num_complex::Complex;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        op1: (&mut Array1<f64>, &mut Array1<f64>),
        op2: (&mut Array1<f64>, &mut Array1<f64>),
        step: f64,
    ) {
        build_kinetic_operator_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            op1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            op2,
            step,
            self.comps.c2.mass_inv,
        );
    }

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        op1: (&mut Array1<Complex<f64>>, &mut Array1<Complex<f64>>),
        op2: (&mut Array1<Complex<f64>>, &mut Array1<Complex<f64>>),
        step: f64,
    ) {
        build_kinetic_operator_complex_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            op1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_complex_2d(
            (&self.grid.x.mom, &self.grid.y.mom),
            op2,
            step,
            self.comps.c2.mass_inv,
        );
    }

    pub(crate) fn build_rotating_operator_cpu(
        &self,
        op1: (&mut Array2<f64>, &mut Array2<f64>),
        op2: (&mut Array2<f64>, &mut Array2<f64>),
        step: f64,
        omega: f64,
    ) {
        build_rotating_operator_2d(
            (&self.grid.x, &self.grid.y),
            op1,
            step,
            self.comps.c1.mass_inv,
            omega,
        );

        build_rotating_operator_2d(
            (&self.grid.x, &self.grid.y),
            op2,
            step,
            self.comps.c2.mass_inv,
            omega,
        );
    }

    pub(crate) fn build_rotating_operator_complex_cpu(
        &self,
        op1: (&mut Array2<Complex<f64>>, &mut Array2<Complex<f64>>),
        op2: (&mut Array2<Complex<f64>>, &mut Array2<Complex<f64>>),
        step: f64,
        omega: f64,
    ) {
        build_rotating_operator_complex_2d(
            (&self.grid.x, &self.grid.y),
            op1,
            step,
            self.comps.c1.mass_inv,
            omega,
        );

        build_rotating_operator_complex_2d(
            (&self.grid.x, &self.grid.y),
            op2,
            step,
            self.comps.c2.mass_inv,
            omega,
        );
    }

    pub(crate) fn apply_gp_operator_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        omega: Option<f64>,
    ) {
        let (selected, other) = match component {
            ComponentId::First => (&mut self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&mut self.comps.c2, &self.comps.c1),
        };
        if let Some(omega) = omega {
            apply_rotating_operator(
                &mut selected.psi,
                &mut self.workspace.cpu1,
                &self.grid,
                selected.mass_inv,
                omega,
            );
        } else {
            apply_kinetic_operator(
                &selected.psi,
                &mut self.workspace.cpu1,
                &self.grid,
                selected.mass_inv,
            );
        }

        Zip::indexed(self.workspace.cpu1.view_mut())
            .and(&selected.psi)
            .and(&other.psi)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .for_each(|((i, j), h_psi_ij, &psi_ij, other_ij)| {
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
