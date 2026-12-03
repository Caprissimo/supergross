use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    /// Plots the density $n(x) = |\psi(x)|^2$ against position $x$ and saves it
    /// as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::curve::plot_density_curve(
            path.as_ref(),
            ("x", self.grid.x.pos.view()),
            [self.comps.c1.psi.view()],
        )
    }
}
