use ndarray::Zip;

use super::super::Observables3D1C;
use super::helpers::{ComponentPositionEnergy, compute_residual};
use super::three_dimensions::{self, MomentumQuantities, PositionMoments};
use crate::condensate::Condensate;
use crate::numerics::{component_norm_sqr, integrate_map};
use crate::system::System3D1C;

#[derive(Debug, Default, Clone, Copy)]
struct PositionQuantities {
    component_energy: ComponentPositionEnergy,
    interaction_energy: f64,
    moments: PositionMoments,
}

impl Condensate<System3D1C> {
    pub(crate) fn observables_cpu(&self, time: f64) -> Observables3D1C {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        let kinetic_energy = 0.5
            * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr);
        let total_energy = kinetic_energy
            + position.component_energy.trap
            + position.interaction_energy;
        let chemical_potential = (kinetic_energy
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr;
        let position_norm = position.moments.norm_sqr;
        let momentum_norm = momentum.norm_sqr;
        let residual = self.residual_cpu(time);

        Observables3D1C {
            kinetic_energy,
            trap_energy: position.component_energy.trap,
            interaction_energy: position.interaction_energy,
            total_energy,
            chemical_potential,
            position_axes: (
                position.moments.x / position_norm,
                position.moments.y / position_norm,
                position.moments.z / position_norm,
            ),
            position_sqr_axes: (
                position.moments.x_sqr / position_norm,
                position.moments.y_sqr / position_norm,
                position.moments.z_sqr / position_norm,
            ),
            position_sqr: (position.moments.x_sqr
                + position.moments.y_sqr
                + position.moments.z_sqr)
                / position_norm,
            momentum_axes: (
                momentum.px / momentum_norm,
                momentum.py / momentum_norm,
                momentum.pz / momentum_norm,
            ),
            momentum_sqr_axes: (
                momentum.px_sqr / momentum_norm,
                momentum.py_sqr / momentum_norm,
                momentum.pz_sqr / momentum_norm,
            ),
            momentum_sqr: (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
                / momentum_norm,
            norm_sqr: position_norm,
            residual,
        }
    }

    pub(crate) fn kinetic_energy_cpu(&self) -> f64 {
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
    }

    pub(crate) fn trap_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(
            &self.comps.c1.psi,
            self.grid.dxdydz,
            |(i, j, k), psi_ijk| {
                (self.comps.c1.v_ext)(
                    (
                        self.grid.x.pos[i],
                        self.grid.y.pos[j],
                        self.grid.z.pos[k],
                    ),
                    time,
                ) * psi_ijk.norm_sqr()
            },
        )
    }

    pub(crate) fn interaction_energy_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdydz, |_, psi_ijk| {
            (self.comps.e_int)(psi_ijk.norm_sqr(), time)
        })
    }

    pub(crate) fn interaction_potential_integral_cpu(&self, time: f64) -> f64 {
        integrate_map(&self.comps.c1.psi, self.grid.dxdydz, |_, psi_ijk| {
            (self.comps.c1.v_int)(psi_ijk.norm_sqr(), time) * psi_ijk.norm_sqr()
        })
    }

    pub(crate) fn total_energy_cpu(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        0.5 * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.component_energy.trap
            + position.interaction_energy
    }

    pub(crate) fn chemical_potential_cpu(&self, time: f64) -> f64 {
        let position = self.position_quantities(time);
        let momentum = self.momentum_quantities();
        (0.5 * self.comps.c1.mass_inv
            * (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            + position.component_energy.trap
            + position.component_energy.interaction_potential)
            / position.moments.norm_sqr
    }

    pub(crate) fn position_axes_cpu(&self) -> (f64, f64, f64) {
        let moments =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (
            moments.x / moments.norm_sqr,
            moments.y / moments.norm_sqr,
            moments.z / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_axes_cpu(&self) -> (f64, f64, f64) {
        let moments =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (
            moments.x_sqr / moments.norm_sqr,
            moments.y_sqr / moments.norm_sqr,
            moments.z_sqr / moments.norm_sqr,
        )
    }

    pub(crate) fn position_sqr_cpu(&self) -> f64 {
        let moments =
            three_dimensions::position_moments(&self.comps.c1.psi, &self.grid);
        (moments.x_sqr + moments.y_sqr + moments.z_sqr) / moments.norm_sqr
    }

    pub(crate) fn momentum_axes_cpu(&self) -> (f64, f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px / momentum.norm_sqr,
            momentum.py / momentum.norm_sqr,
            momentum.pz / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_axes_cpu(&self) -> (f64, f64, f64) {
        let momentum = self.momentum_quantities();
        (
            momentum.px_sqr / momentum.norm_sqr,
            momentum.py_sqr / momentum.norm_sqr,
            momentum.pz_sqr / momentum.norm_sqr,
        )
    }

    pub(crate) fn momentum_sqr_cpu(&self) -> f64 {
        let momentum = self.momentum_quantities();
        (momentum.px_sqr + momentum.py_sqr + momentum.pz_sqr)
            / momentum.norm_sqr
    }

    pub(crate) fn norm_sqr_cpu(&self) -> f64 {
        component_norm_sqr(&self.comps.c1.psi, self.grid.dxdydz)
    }

    pub(crate) fn residual_cpu(&self, time: f64) -> f64 {
        let mut h_psi = self.comps.workspace.lock().unwrap();
        self.apply_gpe_operator_into(&self.comps.c1.psi, &mut h_psi, time);
        compute_residual(&self.comps.c1.psi, &mut h_psi, self.grid.dxdydz)
    }

    fn position_quantities(&self, time: f64) -> PositionQuantities {
        let mut quantities = Zip::indexed(&self.comps.c1.psi).par_fold(
            PositionQuantities::default,
            |mut quantities, (i, j, k), psi_ijk| {
                let density = psi_ijk.norm_sqr();
                let x = self.grid.x.pos[i];
                let y = self.grid.y.pos[j];
                let z = self.grid.z.pos[k];
                let trap_potential = (self.comps.c1.v_ext)((x, y, z), time);
                let interaction_energy_density =
                    (self.comps.e_int)(density, time);
                let interaction_potential =
                    (self.comps.c1.v_int)(density, time);

                quantities.component_energy.add(
                    trap_potential,
                    interaction_potential,
                    density,
                );
                quantities.interaction_energy += interaction_energy_density;
                quantities.moments.add(x, y, z, density);

                quantities
            },
            |mut left, right| {
                left.component_energy.merge(right.component_energy);
                left.interaction_energy += right.interaction_energy;
                left.moments.merge(right.moments);

                left
            },
        );

        quantities.component_energy.scale(self.grid.dxdydz);
        quantities.interaction_energy *= self.grid.dxdydz;
        quantities.moments.scale(self.grid.dxdydz);

        quantities
    }

    fn momentum_quantities(&self) -> MomentumQuantities {
        let mut psi_p = self.comps.workspace.lock().unwrap();
        three_dimensions::momentum_quantities(
            &self.comps.c1.psi,
            &mut psi_p,
            &self.grid,
        )
    }
}
