use std::sync::Mutex;

use ndarray::{Array, Dimension};
use num_complex::Complex;

use super::component::Component;

pub struct TwoComponents<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) c1: Component<D, Ext, Int>,
    pub(crate) c2: Component<D, Ext, Int>,
    pub(crate) e_int: Int,
    pub(crate) workspace: Mutex<Array<Complex<f64>, D>>,
}

impl<D, Ext, Int> TwoComponents<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) fn new(
        (psi1, psi2): (Array<Complex<f64>, D>, Array<Complex<f64>, D>),
        (normalization1, normalization2): (f64, f64),
        #[cfg(feature = "cuda")] measure: f64,
        (mass1, mass2): (f64, f64),
        (v_ext1, v_ext2): (Ext, Ext),
        (v_int1, v_int2): (Int, Int),
        e_int: Int,
        workspace: Array<Complex<f64>, D>,
    ) -> Self {
        Self {
            c1: Component::new(
                psi1,
                normalization1,
                #[cfg(feature = "cuda")]
                measure,
                mass1,
                v_ext1,
                v_int1,
            ),
            c2: Component::new(
                psi2,
                normalization2,
                #[cfg(feature = "cuda")]
                measure,
                mass2,
                v_ext2,
                v_int2,
            ),
            e_int,
            workspace: Mutex::new(workspace),
        }
    }
}
