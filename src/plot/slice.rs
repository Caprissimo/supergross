use ndarray::{ArrayView1, ArrayView2, ArrayView3};
use num_complex::Complex;

use super::Slice;
use crate::error::Result;
use crate::grid::Grid3D;

pub(super) struct SelectedSlice<'a, const N: usize> {
    pub axes: [(&'static str, ArrayView1<'a, f64>); 2],
    pub components: [ArrayView2<'a, Complex<f64>>; N],
}

impl Slice {
    pub(super) fn select<'a, const N: usize>(
        self,
        grid: &'a Grid3D,
        components: [ArrayView3<'a, Complex<f64>>; N],
    ) -> Result<SelectedSlice<'a, N>> {
        let (axis, index) = self.axis_index(grid)?;
        let axes = match self {
            Self::Xy { .. } => {
                [("x", grid.x.pos.view()), ("y", grid.y.pos.view())]
            }
            Self::Xz { .. } => {
                [("x", grid.x.pos.view()), ("z", grid.z.pos.view())]
            }
            Self::Yz { .. } => {
                [("y", grid.y.pos.view()), ("z", grid.z.pos.view())]
            }
        };

        Ok(SelectedSlice {
            axes,
            components: components.map(|psi| psi.index_axis_move(axis, index)),
        })
    }
}
