use std::sync::Mutex;

use ndarray::{Array, Dimension};
use num_complex::Complex;

use super::component::Component;

pub struct OneComponent<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) c1: Component<D, Ext, Int>,
    pub(crate) e_int: Int,
    pub(crate) workspace: Mutex<Array<Complex<f64>, D>>,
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
            c1: Component::new(psi, normalization, mass, v_ext, v_int),
            e_int,
            workspace: Mutex::new(workspace),
        }
    }
}
