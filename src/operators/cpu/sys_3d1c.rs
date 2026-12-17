use super::rotation::{
    build_rotating_operator_2d, build_rotating_operator_3d,
    build_rotating_operator_complex_2d,
};
use super::three_dimensions::{
    apply_kinetic_operator, apply_rotating_operator,
};
use super::{
    RotatingOperator3D, build_kinetic_operator_3d,
    build_kinetic_operator_complex_3d,
};
use ndarray::parallel::prelude::*;

use ndarray::{Array1, Zip};
use num_complex::Complex;

use crate::condensate::Condensate;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        op: (&mut Array1<f64>, &mut Array1<f64>, &mut Array1<f64>),
        step: f64,
    ) {
        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            op,
            step,
            self.comps.c1.mass_inv,
        );
    }

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        op: (
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
        ),
        step: f64,
    ) {
        build_kinetic_operator_complex_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            op,
            step,
            self.comps.c1.mass_inv,
        );
    }

    pub(crate) fn build_rotating_operator_cpu(
        &self,
        op: &mut RotatingOperator3D<f64>,
        step: f64,
        omega: (f64, f64, f64),
        op_omega: Option<(f64, f64, f64)>,
    ) {
        build_rotating_operator_3d(
            &self.grid,
            op,
            step,
            self.comps.c1.mass_inv,
            omega,
            op_omega,
            build_rotating_operator_2d,
        );
    }

    pub(crate) fn build_rotating_operator_complex_cpu(
        &self,
        op: &mut RotatingOperator3D<Complex<f64>>,
        step: f64,
        omega: (f64, f64, f64),
        op_omega: Option<(f64, f64, f64)>,
    ) {
        build_rotating_operator_3d(
            &self.grid,
            op,
            step,
            self.comps.c1.mass_inv,
            omega,
            op_omega,
            build_rotating_operator_complex_2d,
        );
    }

    pub(crate) fn apply_gp_operator_cpu(
        &mut self,
        time: f64,
        omega: Option<(f64, f64, f64)>,
    ) {
        if let Some(omega) = omega {
            apply_rotating_operator(
                &mut self.comps.c1.psi,
                &mut self.workspace.cpu1,
                &self.grid,
                self.comps.c1.mass_inv,
                omega,
            );
        } else {
            apply_kinetic_operator(
                &self.comps.c1.psi,
                &mut self.workspace.cpu1,
                &self.grid,
                self.comps.c1.mass_inv,
            );
        }

        if self.dipolar_interaction.is_some() {
            let phi = self.workspace.cpu2.as_ref().unwrap();
            Zip::indexed(self.workspace.cpu1.view_mut())
                .and(&self.comps.c1.psi)
                .and(phi)
                .into_par_iter()
                .with_min_len(MIN_PAR_LEN)
                .for_each(|((i, j, k), h_psi_ijk, &psi_ijk, phi_ijk)| {
                    let density = psi_ijk.norm_sqr();
                    let potential = (self.comps.c1.v_ext)(
                        (
                            self.grid.x.pos[i],
                            self.grid.y.pos[j],
                            self.grid.z.pos[k],
                        ),
                        time,
                    ) + (self.comps.c1.v_int)(density, time)
                        + phi_ijk.re;

                    *h_psi_ijk += potential * psi_ijk;
                });
        } else {
            Zip::indexed(self.workspace.cpu1.view_mut())
                .and(&self.comps.c1.psi)
                .into_par_iter()
                .with_min_len(MIN_PAR_LEN)
                .for_each(|((i, j, k), h_psi_ijk, &psi_ijk)| {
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
                });
        }
    }
}
