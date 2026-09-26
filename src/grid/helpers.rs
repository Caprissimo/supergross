use std::f64::consts::PI;

use ndarray::Array1;
use rayon::prelude::*;

pub(crate) fn position_grid(n: usize, l: f64) -> Array1<f64> {
    let d = l / n as f64;
    Array1::from_vec(
        (0..n)
            .into_par_iter()
            .map(|i| -l / 2.0 + d * i as f64)
            .collect(),
    )
}

pub(crate) fn momentum_grid(n: usize, l: f64) -> Array1<f64> {
    let p_factor = 2.0 * PI / l;
    Array1::from_vec(
        (0..n)
            .into_par_iter()
            .map(|i| {
                let j = if i < n / 2 {
                    i as isize
                } else {
                    i as isize - n as isize
                };

                p_factor * j as f64
            })
            .collect(),
    )
}
