use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    /// Plots the density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ as a heatmap in
    /// the $xy$ plane and saves it as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view()],
        )
    }
}
