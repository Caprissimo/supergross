use ndarray::{Array, Dimension, NdIndex, Zip};
use num_complex::Complex;

use crate::numerics::{component_norm_sqr_cpu, integrate_map};

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct ComponentPositionEnergy {
    pub(super) trap: f64,
    pub(super) interaction_potential: f64,
}

impl ComponentPositionEnergy {
    pub(super) fn add(
        &mut self,
        trap_potential: f64,
        interaction_potential: f64,
        density: f64,
    ) {
        self.trap += trap_potential * density;
        self.interaction_potential += interaction_potential * density;
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.trap += other.trap;
        self.interaction_potential += other.interaction_potential;
    }

    pub(super) fn scale(&mut self, weight: f64) {
        self.trap *= weight;
        self.interaction_potential *= weight;
    }
}

pub(super) fn compute_residual<D>(
    psi: &Array<Complex<f64>, D>,
    h_psi: &mut Array<Complex<f64>, D>,
    measure: f64,
) -> f64
where
    D: Dimension + Copy,
    D::Pattern: NdIndex<D> + Send,
{
    let psi_norm_sqr = component_norm_sqr_cpu(psi, measure);
    let chemical_potential = integrate_map(psi, measure, |index, psi_i| {
        (psi_i.conj() * h_psi[index]).re
    }) / psi_norm_sqr;

    let h_psi_norm_sqr = component_norm_sqr_cpu(h_psi, measure);

    Zip::from(h_psi.view_mut())
        .and(psi)
        .par_for_each(|h_psi_i, &psi_i| {
            *h_psi_i -= chemical_potential * psi_i;
        });

    let residual_norm_sqr = component_norm_sqr_cpu(h_psi, measure);
    if h_psi_norm_sqr == 0.0 {
        0.0
    } else {
        (residual_norm_sqr / h_psi_norm_sqr).sqrt()
    }
}
