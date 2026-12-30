use ndarray::{Array, Array2, Array3, Dimension};
use ndrustfft::{ndfft_inplace_par, ndfft_par, ndifft_inplace_par};
use num_complex::Complex;

use crate::grid::{Axis, Grid2D, Grid3D};

pub(crate) fn fft_into_cpu<D: Dimension>(
    input: &Array<Complex<f64>, D>,
    output: &mut Array<Complex<f64>, D>,
    axis: &Axis,
) {
    ndfft_par(input, output, &axis.fft, axis.index);
}

pub(crate) fn fft_inplace_cpu<D: Dimension>(
    data: &mut Array<Complex<f64>, D>,
    axis: &Axis,
) {
    ndfft_inplace_par(data, &axis.fft, axis.index);
}

pub(crate) fn ifft_inplace_cpu<D: Dimension>(
    data: &mut Array<Complex<f64>, D>,
    axis: &Axis,
) {
    ndifft_inplace_par(data, &axis.fft, axis.index);
}

pub(crate) fn fft_2d_into_cpu(
    input: &Array2<Complex<f64>>,
    output: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
) {
    fft_into_cpu(input, output, &grid.y);
    fft_inplace_cpu(output, &grid.x);
}

pub(crate) fn fft_2d_inplace_cpu(
    data: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
) {
    fft_inplace_cpu(data, &grid.y);
    fft_inplace_cpu(data, &grid.x);
}

pub(crate) fn ifft_2d_inplace_cpu(
    data: &mut Array2<Complex<f64>>,
    grid: &Grid2D,
) {
    ifft_inplace_cpu(data, &grid.x);
    ifft_inplace_cpu(data, &grid.y);
}

pub(crate) fn fft_3d_into_cpu(
    input: &Array3<Complex<f64>>,
    output: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
) {
    fft_into_cpu(input, output, &grid.z);
    fft_inplace_cpu(output, &grid.y);
    fft_inplace_cpu(output, &grid.x);
}

pub(crate) fn fft_3d_inplace_cpu(
    data: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
) {
    fft_inplace_cpu(data, &grid.z);
    fft_inplace_cpu(data, &grid.y);
    fft_inplace_cpu(data, &grid.x);
}

pub(crate) fn ifft_3d_inplace_cpu(
    data: &mut Array3<Complex<f64>>,
    grid: &Grid3D,
) {
    ifft_inplace_cpu(data, &grid.x);
    ifft_inplace_cpu(data, &grid.y);
    ifft_inplace_cpu(data, &grid.z);
}
