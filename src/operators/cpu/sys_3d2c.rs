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

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::numerics::MIN_PAR_LEN;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        op1: (&mut Array1<f64>, &mut Array1<f64>, &mut Array1<f64>),
        op2: (&mut Array1<f64>, &mut Array1<f64>, &mut Array1<f64>),
        step: f64,
    ) {
        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            op1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            op2,
            step,
            self.comps.c2.mass_inv,
        );
    }

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        op1: (
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
        ),
        op2: (
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
        ),
        step: f64,
    ) {
        build_kinetic_operator_complex_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            op1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_complex_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            op2,
            step,
            self.comps.c2.mass_inv,
        );
    }

    pub(crate) fn build_rotating_operator_cpu(
        &self,
        op1: &mut RotatingOperator3D<f64>,
        op2: &mut RotatingOperator3D<f64>,
        step: f64,
        omega: (f64, f64, f64),
        op_omega: Option<(f64, f64, f64)>,
    ) {
        build_rotating_operator_3d(
            &self.grid,
            op1,
            step,
            self.comps.c1.mass_inv,
            omega,
            op_omega,
            build_rotating_operator_2d,
        );

        build_rotating_operator_3d(
            &self.grid,
            op2,
            step,
            self.comps.c2.mass_inv,
            omega,
            op_omega,
            build_rotating_operator_2d,
        );
    }

    pub(crate) fn build_rotating_operator_complex_cpu(
        &self,
        op1: &mut RotatingOperator3D<Complex<f64>>,
        op2: &mut RotatingOperator3D<Complex<f64>>,
        step: f64,
        omega: (f64, f64, f64),
        op_omega: Option<(f64, f64, f64)>,
    ) {
        build_rotating_operator_3d(
            &self.grid,
            op1,
            step,
            self.comps.c1.mass_inv,
            omega,
            op_omega,
            build_rotating_operator_complex_2d,
        );

        build_rotating_operator_3d(
            &self.grid,
            op2,
            step,
            self.comps.c2.mass_inv,
            omega,
            op_omega,
            build_rotating_operator_complex_2d,
        );
    }

    pub(crate) fn apply_gp_operator_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
        omega: Option<(f64, f64, f64)>,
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
            .for_each(|((i, j, k), h_psi_ijk, &psi_ijk, other_ijk)| {
                let selected_density = psi_ijk.norm_sqr();
                let other_density = other_ijk.norm_sqr();
                let densities = match component {
                    ComponentId::First => (selected_density, other_density),
                    ComponentId::Second => (other_density, selected_density),
                };
                let potential = (selected.v_ext)(
                    (
                        self.grid.x.pos[i],
                        self.grid.y.pos[j],
                        self.grid.z.pos[k],
                    ),
                    time,
                ) + (selected.v_int)(densities, time);

                *h_psi_ijk += potential * psi_ijk;
            });
    }
}
