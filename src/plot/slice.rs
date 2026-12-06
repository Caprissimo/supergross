use ndarray::{ArrayView1, ArrayView2, ArrayView3, Axis};
use num_complex::Complex;

use super::helpers::nearest_grid_index;
use crate::error::Result;
use crate::grid::Grid3D;

/// A coordinate-plane slice of a three-dimensional system.
///
/// Uses the sampled coordinate nearest to the requested position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Slice {
    /// A slice parallel to the $xy$ plane.
    Xy {
        /// Requested $z$ coordinate.
        z: f64,
    },
    /// A slice parallel to the $xz$ plane.
    Xz {
        /// Requested $y$ coordinate.
        y: f64,
    },
    /// A slice parallel to the $yz$ plane.
    Yz {
        /// Requested $x$ coordinate.
        x: f64,
    },
}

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
        let (axes, axis, name, position, coordinates) = match self {
            Self::Xy { z } => (
                [("x", grid.x.pos.view()), ("y", grid.y.pos.view())],
                Axis(2),
                "z",
                z,
                grid.z.pos.view(),
            ),
            Self::Xz { y } => (
                [("x", grid.x.pos.view()), ("z", grid.z.pos.view())],
                Axis(1),
                "y",
                y,
                grid.y.pos.view(),
            ),
            Self::Yz { x } => (
                [("y", grid.y.pos.view()), ("z", grid.z.pos.view())],
                Axis(0),
                "x",
                x,
                grid.x.pos.view(),
            ),
        };
        let index = nearest_grid_index(name, position, coordinates)?;

        Ok(SelectedSlice {
            axes,
            components: components.map(|psi| psi.index_axis_move(axis, index)),
        })
    }
}
