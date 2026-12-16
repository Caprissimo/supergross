use ndarray::parallel::prelude::*;
use ndarray::{Array, Dimension, Zip};

use super::MIN_PAR_LEN;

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
            .with_min_len(MIN_PAR_LEN)
            .map(|(idx, val)| integrand(idx, val))
            .sum::<f64>()
}

pub(crate) fn integrate_map2<A, B, D, F>(
    values1: &Array<A, D>,
    values2: &Array<B, D>,
    weight: f64,
    integrand: F,
) -> f64
where
    A: Sync,
    B: Sync,
    D: Dimension + Copy,
    D::Pattern: Send,
    F: Fn(D::Pattern, &A, &B) -> f64 + Send + Sync,
{
    weight
        * Zip::indexed(values1)
            .and(values2)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .map(|(idx, values1, values2)| integrand(idx, values1, values2))
            .sum::<f64>()
}
