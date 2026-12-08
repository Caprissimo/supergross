use ndarray::{ArrayView1, ArrayView2, ArrayView3, Axis, Ix3};
use num_complex::Complex;

use super::Slice;
use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::grid::Grid3D;
use crate::system::System;

pub(super) struct SelectedSlice<'a, const N: usize> {
    pub axes: [(&'static str, ArrayView1<'a, f64>); 2],
    pub components: [ArrayView2<'a, Complex<f64>>; N],
}

impl Slice {
    pub(super) fn axes(
        self,
        grid: &Grid3D,
    ) -> [(&'static str, ArrayView1<'_, f64>); 2] {
        match self {
            Self::Xy { .. } => {
                [("x", grid.x.pos.view()), ("y", grid.y.pos.view())]
            }
            Self::Xz { .. } => {
                [("x", grid.x.pos.view()), ("z", grid.z.pos.view())]
            }
            Self::Yz { .. } => {
                [("y", grid.y.pos.view()), ("z", grid.z.pos.view())]
            }
        }
    }

    pub(super) fn select<'a, const N: usize>(
        self,
        grid: &'a Grid3D,
        components: [ArrayView3<'a, Complex<f64>>; N],
    ) -> Result<SelectedSlice<'a, N>> {
        let (axis, index) = self.axis_index(grid)?;

        Ok(SelectedSlice {
            axes: self.axes(grid),
            components: components.map(|psi| psi.index_axis_move(axis, index)),
        })
    }
}

impl<S: System<Grid = Grid3D>> Condensate<S> {
    pub(super) fn animation_plane(
        &self,
        slice: Option<Slice>,
    ) -> Result<(
        [(&'static str, ArrayView1<'_, f64>); 2],
        Option<(Ix3, Axis, usize)>,
    )> {
        match slice {
            Some(slice) => {
                let (axis, index) = slice.axis_index(&self.grid)?;
                let shape =
                    Ix3(self.grid.x.size, self.grid.y.size, self.grid.z.size);
                Ok((slice.axes(&self.grid), Some((shape, axis, index))))
            }
            None => {
                let slice = self.slice.ok_or(SuperGrossError::InvalidArgument {
                    name: "slice",
                    reason: "call set_slice with the plane used to record the 2D snapshots",
                })?;
                Ok((slice.axes(&self.grid), None))
            }
        }
    }
}
