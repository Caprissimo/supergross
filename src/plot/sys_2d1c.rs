use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    /// Plots the density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ as a heatmap
    /// and saves the result as a PNG file at `path`.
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

    /// Plots the phase $\arg\psi(\mathbf{r})$ as a heatmap and saves the
    /// result as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_phase(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_phase_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view()],
        )
    }

    /// Plots density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ and phase
    /// $\arg\psi(\mathbf{r})$ as heatmaps and saves the result as a PNG file
    /// at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_density_and_phase(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_density_and_phase_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view()],
        )
    }
}
