use std::f64::consts::TAU;

use ndarray::{Array1, Array2, Array3, array};
use num_complex::Complex;

use crate::error::SuperGrossError;
use crate::grid::{Grid1D, Grid2D, Grid3D};

use super::{
    component_norm_sqr_cpu, fft_2d_inplace_cpu, fft_2d_into_cpu,
    fft_3d_inplace_cpu, fft_3d_into_cpu, fft_inplace_cpu, fft_into_cpu,
    ifft_2d_inplace_cpu, ifft_3d_inplace_cpu, ifft_inplace_cpu, integrate_map,
    integrate_map2, normalize_component_cpu,
};

#[test]
fn integrate_map_basic() {
    let values = array![1.0, 2.0, 3.0, 4.0];
    let integral = integrate_map(&values, 0.5, |_, &x| x * x);

    assert_eq!(integral, 15.0);
}

#[test]
fn integrate_map2_basic() {
    let a = array![1.0, 2.0, 3.0, 4.0];
    let b = array![4.0, 3.0, 2.0, 1.0];
    let integral = integrate_map2(&a, &b, 0.5, |_, &x, &y| x * y);

    assert_eq!(integral, 10.0);
}

#[test]
fn component_norm_sqr_basic() {
    let psi = array![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)];
    let norm_sqr = component_norm_sqr_cpu(&psi, 0.5);

    assert_eq!(norm_sqr, 15.0);
}

#[test]
fn normalize_component_basic() {
    let mut psi = array![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)];
    normalize_component_cpu(&mut psi, 0.5, 60.0).unwrap();

    assert_eq!(psi, array![Complex::new(2.0, 4.0), Complex::new(6.0, 8.0)]);
}

#[test]
fn normalize_component_invalid_input() {
    for value in [0.0, f64::NAN, f64::INFINITY] {
        let mut psi = array![Complex::new(value, 0.0)];
        let result = normalize_component_cpu(&mut psi, 0.5, 1.0);

        assert!(matches!(
            result,
            Err(SuperGrossError::NormalizationFailed { .. })
        ));
        assert_eq!(psi[0].re.to_bits(), value.to_bits());
        assert_eq!(psi[0].im, 0.0);
    }
}

#[test]
fn normalize_component_invalid_target() {
    let input = array![Complex::new(1.0, 2.0)];
    for target in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut psi = input.clone();
        let result = normalize_component_cpu(&mut psi, 0.5, target);

        assert!(matches!(
            result,
            Err(SuperGrossError::NormalizationFailed { .. })
        ));
        assert_eq!(psi, input);
    }
}

#[test]
fn fft_1d_basic() {
    let points = 32;
    let grid = Grid1D::new(points, 1.0);
    let input = Array1::from_shape_fn(points, |i| {
        Complex::from_polar(1.0, TAU * i as f64 / points as f64)
    });
    let mut inplace = input.clone();
    let mut output = Array1::zeros(points);

    fft_into_cpu(&input, &mut output, &grid.x);
    assert_eq!(input, inplace);
    fft_inplace_cpu(&mut inplace, &grid.x);
    for (i, &value) in output.iter().enumerate() {
        let expected = if i == 1 { points as f64 } else { 0.0 };
        assert!((value - expected).norm() < 1e-12);
        assert!((inplace[i] - value).norm() < 1e-12);
    }

    ifft_inplace_cpu(&mut inplace, &grid.x);
    for (&actual, &expected) in inplace.iter().zip(&input) {
        assert!((actual - expected).norm() < 1e-12);
    }
}

#[test]
fn fft_2d_basic() {
    let (nx, ny) = (16, 32);
    let shape = (nx, ny);
    let grid = Grid2D::new(shape, (1.0, 1.0));
    let input = Array2::from_shape_fn(shape, |(i, j)| {
        let phase = i as f64 / nx as f64 + 2.0 * j as f64 / ny as f64;
        Complex::from_polar(1.0, TAU * phase)
    });
    let mut inplace = input.clone();
    let mut output = Array2::zeros(shape);

    fft_2d_into_cpu(&input, &mut output, &grid);
    assert_eq!(input, inplace);
    fft_2d_inplace_cpu(&mut inplace, &grid);
    for (index, &value) in output.indexed_iter() {
        let expected = if index == (1, 2) {
            input.len() as f64
        } else {
            0.0
        };
        assert!((value - expected).norm() < 1e-12);
        assert!((inplace[index] - value).norm() < 1e-12);
    }

    ifft_2d_inplace_cpu(&mut inplace, &grid);
    for (&actual, &expected) in inplace.iter().zip(&input) {
        assert!((actual - expected).norm() < 1e-12);
    }
}

#[test]
fn fft_3d_basic() {
    let (nx, ny, nz) = (8, 16, 32);
    let shape = (nx, ny, nz);
    let grid = Grid3D::new(shape, (1.0, 1.0, 1.0));
    let input = Array3::from_shape_fn(shape, |(i, j, k)| {
        let phase = i as f64 / nx as f64
            + 2.0 * j as f64 / ny as f64
            + 3.0 * k as f64 / nz as f64;
        Complex::from_polar(1.0, TAU * phase)
    });
    let mut inplace = input.clone();
    let mut output = Array3::zeros(shape);

    fft_3d_into_cpu(&input, &mut output, &grid);
    assert_eq!(input, inplace);
    fft_3d_inplace_cpu(&mut inplace, &grid);
    for (index, &value) in output.indexed_iter() {
        let expected = if index == (1, 2, 3) {
            input.len() as f64
        } else {
            0.0
        };
        assert!((value - expected).norm() < 1e-11);
        assert!((inplace[index] - value).norm() < 1e-12);
    }

    ifft_3d_inplace_cpu(&mut inplace, &grid);
    for (&actual, &expected) in inplace.iter().zip(&input) {
        assert!((actual - expected).norm() < 1e-12);
    }
}
