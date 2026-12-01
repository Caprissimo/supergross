use super::three_dimensions::{
    apply_kinetic_operator, apply_rotating_operator,
};
use super::{build_kinetic_operator_3d, build_kinetic_operator_complex_3d};

use ndarray::{Array1, Zip};
use num_complex::Complex;

use crate::components::ComponentId;
use crate::condensate::Condensate;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    pub(crate) fn build_kinetic_operator_cpu(
        &self,
        operator_c1: (&mut Array1<f64>, &mut Array1<f64>, &mut Array1<f64>),
        operator_c2: (&mut Array1<f64>, &mut Array1<f64>, &mut Array1<f64>),
        step: f64,
    ) {
        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            operator_c1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            operator_c2,
            step,
            self.comps.c2.mass_inv,
        );
    }

    pub(crate) fn build_kinetic_operator_complex_cpu(
        &self,
        operator_c1: (
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
        ),
        operator_c2: (
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
            &mut Array1<Complex<f64>>,
        ),
        step: f64,
    ) {
        build_kinetic_operator_complex_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            operator_c1,
            step,
            self.comps.c1.mass_inv,
        );

        build_kinetic_operator_complex_3d(
            (&self.grid.x.mom, &self.grid.y.mom, &self.grid.z.mom),
            operator_c2,
            step,
            self.comps.c2.mass_inv,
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
            .par_for_each(|(i, j, k), h_psi_ijk, &psi_ijk, other_ijk| {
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
