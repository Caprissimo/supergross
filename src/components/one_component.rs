use std::sync::Mutex;

use ndarray::{Array, Dimension};
use num_complex::Complex;

pub struct OneComponent<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) psi: Array<Complex<f64>, D>,
    pub(crate) workspace: Mutex<Array<Complex<f64>, D>>,
    pub(crate) normalization: f64,
    pub(crate) mass: f64,
    pub(crate) mass_inv: f64,
    pub(crate) v_ext: Ext,
    pub(crate) v_int: Int,
    pub(crate) e_int: Int,
}

impl<D, Ext, Int> OneComponent<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) fn new(
        psi: Array<Complex<f64>, D>,
        workspace: Array<Complex<f64>, D>,
        normalization: f64,
        mass: f64,
        v_ext: Ext,
        v_int: Int,
        e_int: Int,
    ) -> Self {
        Self {
            psi,
            workspace: Mutex::new(workspace),
            normalization,
            mass,
            mass_inv: 1.0 / mass,
            v_ext,
            v_int,
            e_int,
        }
    }
}
