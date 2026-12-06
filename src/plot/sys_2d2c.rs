use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap, with one panel
    /// per component, and saves the result as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Plots each component's phase $\arg\psi_j(\mathbf{r})$ as a heatmap,
    /// with one panel per component, and saves the result as a PNG file at
    /// `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_phase(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_phase_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ and phase
    /// $\arg\psi_j(\mathbf{r})$ as heatmaps, with one row per component, and
    /// saves the result as a PNG file at `path`.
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
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }
}
