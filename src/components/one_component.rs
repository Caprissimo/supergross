use ndarray::{Array, Dimension};
use num_complex::Complex;

pub struct OneComponent<D, VExt, VInt, EInt>
where
    D: Dimension,
{
    pub(crate) psi: Array<Complex<f64>, D>,
    pub(crate) norm: f64,
    pub(crate) mass: f64,
    pub(crate) v_ext: VExt,
    pub(crate) v_int: VInt,
    pub(crate) e_int: EInt,
}

impl<D, VExt, VInt, EInt> OneComponent<D, VExt, VInt, EInt>
where
    D: Dimension,
{
    pub(crate) fn new(
        psi: Array<Complex<f64>, D>,
        norm: f64,
        mass: f64,
        v_ext: VExt,
        v_int: VInt,
        e_int: EInt,
    ) -> Self {
        Self {
            psi,
            norm,
            mass,
            v_ext,
            v_int,
            e_int,
        }
    }
}
