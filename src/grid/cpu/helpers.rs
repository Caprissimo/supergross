use std::f64::consts::PI;

use ndarray::Array1;
use rayon::prelude::*;

use crate::numerics::MIN_PAR_LEN;

pub(crate) fn position_grid(size: usize, l: f64) -> Array1<f64> {
    let d = l / size as f64;
    Array1::from_vec(
        (0..size)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .map(|i| -l / 2.0 + d * i as f64)
            .collect(),
    )
}

pub(crate) fn momentum_grid(size: usize, l: f64) -> Array1<f64> {
    let p_factor = 2.0 * PI / l;
    Array1::from_vec(
        (0..size)
            .into_par_iter()
            .with_min_len(MIN_PAR_LEN)
            .map(|i| {
                let j = if i < size / 2 {
                    i as isize
                } else {
                    i as isize - size as isize
                };

                p_factor * j as f64
            })
            .collect(),
    )
}
