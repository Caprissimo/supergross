use ndarray::{Array1, Zip};

pub(crate) fn build_kinetic_operator(
    p: &Array1<f64>,
    operator: &mut Array1<f64>,
    step: f64,
    mass_inv: f64,
) {
    Zip::from(operator).and(p).par_for_each(|operator, &p| {
        *operator = (-0.5 * step * mass_inv * p * p).exp();
    });
}
