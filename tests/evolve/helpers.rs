use ndarray::{ArrayView, Dimension};
use num_complex::Complex;

pub(super) fn relative_l2_error<D: Dimension>(
    actual: ArrayView<'_, Complex<f64>, D>,
    expected: ArrayView<'_, Complex<f64>, D>,
) -> f64 {
    assert_eq!(actual.shape(), expected.shape());
    let error_sqr: f64 = actual
        .iter()
        .zip(expected.iter())
        .map(|(actual, expected)| (actual - expected).norm_sqr())
        .sum();
    let norm_sqr: f64 = expected.iter().map(|value| value.norm_sqr()).sum();

    (error_sqr / norm_sqr).sqrt()
}
