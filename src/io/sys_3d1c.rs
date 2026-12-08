use std::path::Path;

use super::helpers::{read_order_parameter, write_order_parameter_plane};
use crate::condensate::{Condensate, Slice};
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    /// Reads the order parameter from a `.txt` or `.bin` file and normalizes it
    /// to the target `normalization` set at construction.
    ///
    /// The extension selects the format described by
    /// [`write_order_parameter()`](Self::write_order_parameter).
    /// Requires exactly one complex value per grid point, with no trailing data.
    /// No grid information is stored, and grid shape and physical domain compatibility
    /// are thus the caller's responsibility.
    ///
    /// Returns an error for unsupported extensions, file errors, malformed data,
    /// an incorrect number of values, or failed normalization. Reading overwrites
    /// the existing array directly, and errors may leave it partially overwritten
    /// or unnormalized.
    pub fn read_order_parameter(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.prepare_order_parameter_read(false)?;

        read_order_parameter(
            path,
            &mut self.comps.c1.psi,
            self.grid.dxdydz,
            self.comps.c1.normalization,
        )
    }

    /// Writes the order parameter to a `.txt` or `.bin` file.
    ///
    /// Pass `None` to write the full order parameter and pass `Some(slice)`
    /// to write the plane nearest to the requested coordinate.
    /// This argument applies independently of [`set_slice`](Self::set_slice).
    ///
    /// The extension selects the format:
    /// - `.txt`: one line per grid point, containing whitespace-separated real
    ///   and imaginary parts with full `f64` precision.
    /// - `.bin`: little-endian `f64` values, real then imaginary, occupying
    ///   exactly 16 bytes per grid point.
    ///
    /// Both formats use increasing grid-index order, with `z` varying fastest, then `y`, then `x`,
    /// skipping the fixed axis for a slice. Neither format stores grid or
    /// slice information. An existing file is overwritten.
    ///
    /// Returns an error for a non-finite or out-of-grid slice position, an
    /// unsupported extension, file errors, or failed GPU synchronization.
    pub fn write_order_parameter(
        &mut self,
        path: impl AsRef<Path>,
        slice: Option<Slice>,
    ) -> Result<()> {
        let plane = slice
            .map(|slice| slice.axis_index(&self.grid))
            .transpose()?;
        let psi = self.order_parameter()?;
        write_order_parameter_plane(path, psi, plane)
    }
}
