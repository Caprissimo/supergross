use super::build_kinetic_operator_3d;

use ndarray::{Array1, Zip};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};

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

    pub(crate) fn apply_gp_operator_cpu(
        &mut self,
        component: ComponentId,
        time: f64,
    ) {
        let (selected, other) = match component {
            ComponentId::First => (&self.comps.c1, &self.comps.c2),
            ComponentId::Second => (&self.comps.c2, &self.comps.c1),
        };

        let psi = &selected.psi;
        let h_psi = &mut self.comps.workspace;

        ndfft_par(psi, h_psi, &self.grid.z.fft, 2);
        ndfft_inplace_par(h_psi, &self.grid.y.fft, 1);
        ndfft_inplace_par(h_psi, &self.grid.x.fft, 0);

        Zip::indexed(h_psi.view_mut()).par_for_each(|(i, j, k), h_psi_ijk| {
            let px = self.grid.x.mom[i];
            let py = self.grid.y.mom[j];
            let pz = self.grid.z.mom[k];
            *h_psi_ijk *=
                0.5 * selected.mass_inv * (px * px + py * py + pz * pz);
        });

        ndifft_inplace_par(h_psi, &self.grid.x.fft, 0);
        ndifft_inplace_par(h_psi, &self.grid.y.fft, 1);
        ndifft_inplace_par(h_psi, &self.grid.z.fft, 2);

        Zip::indexed(h_psi.view_mut())
            .and(psi)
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
