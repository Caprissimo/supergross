use ndarray::{ArrayView1, Axis};

use crate::error::{Result, SuperGrossError};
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

impl Slice {
    pub(crate) fn axis_index(self, grid: &Grid3D) -> Result<(Axis, usize)> {
        let (axis, name, position, coordinates) = match self {
            Self::Xy { z } => (Axis(2), "z", z, grid.z.pos.view()),
            Self::Xz { y } => (Axis(1), "y", y, grid.y.pos.view()),
            Self::Yz { x } => (Axis(0), "x", x, grid.x.pos.view()),
        };
        Ok((axis, nearest_grid_index(name, position, coordinates)?))
    }
}

fn nearest_grid_index(
    name: &'static str,
    position: f64,
    coordinates: ArrayView1<'_, f64>,
) -> Result<usize> {
    if !position.is_finite() {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be finite",
        });
    }
    let last = coordinates.len() - 1;
    if !(coordinates[0]..=coordinates[last]).contains(&position) {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be within the sampled grid coordinates",
        });
    }
    let spacing = coordinates[1] - coordinates[0];
    let index = ((position - coordinates[0]) / spacing).round() as usize;

    Ok(index.min(last))
}
