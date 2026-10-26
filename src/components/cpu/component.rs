use ndarray::{Array, Dimension};
use num_complex::Complex;

pub(crate) struct Component<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) psi: Array<Complex<f64>, D>,
    pub(crate) normalization: f64,
    #[cfg(feature = "cuda")]
    pub(crate) target_unweighted_norm: f64,
    pub(crate) mass_inv: f64,
    pub(crate) v_ext: Ext,
    pub(crate) v_int: Int,
}

impl<D, Ext, Int> Component<D, Ext, Int>
where
    D: Dimension,
{
    pub(crate) fn new(
        psi: Array<Complex<f64>, D>,
        normalization: f64,
        #[cfg(feature = "cuda")] measure: f64,
        mass: f64,
        v_ext: Ext,
        v_int: Int,
    ) -> Self {
        Self {
            psi,
            normalization,
            #[cfg(feature = "cuda")]
            target_unweighted_norm: (normalization / measure).sqrt(),
            mass_inv: 1.0 / mass,
            v_ext,
            v_int,
        }
    }
}
