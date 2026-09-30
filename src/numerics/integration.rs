use ndarray::parallel::prelude::*;
use ndarray::{Array, Dimension, Zip};

pub(crate) fn integrate_map<A, D, F>(
    values: &Array<A, D>,
    weight: f64,
    integrand: F,
) -> f64
where
    A: Sync,
    D: Dimension + Copy,
    D::Pattern: Send,
    F: Fn(D::Pattern, &A) -> f64 + Send + Sync,
{
    weight
        * Zip::indexed(values)
            .into_par_iter()
            .map(|(idx, val)| integrand(idx, val))
            .sum::<f64>()
}
