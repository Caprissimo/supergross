use std::path::Path;

use super::Slice;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D1C;

impl Condensate<System3D1C> {
    /// Plots the density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ as a heatmap in
    /// the selected `slice` and saves the result as a PNG file at `path`.
    ///
    /// Uses the sampled coordinate nearest to the requested slice position.
    ///
    /// Returns an error if the slice position is not finite or lies outside
    /// the sampled grid, if `path` does not have a `.png` extension, or if
    /// plotting fails.
    pub fn plot_density_slice(
        &mut self,
        path: impl AsRef<Path>,
        slice: Slice,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        let slice = slice.select(&self.grid, [self.comps.c1.psi.view()])?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            slice.axes,
            slice.components,
        )
    }

    /// Plots the phase $\arg\psi(\mathbf{r})$ as a heatmap in the selected
    /// `slice` and saves the result as a PNG file at `path`.
    ///
    /// Uses the sampled coordinate nearest to the requested slice position.
    ///
    /// Returns an error if the slice position is not finite or lies outside
    /// the sampled grid, if `path` does not have a `.png` extension, or if
    /// plotting fails.
    pub fn plot_phase_slice(
        &mut self,
        path: impl AsRef<Path>,
        slice: Slice,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        let slice = slice.select(&self.grid, [self.comps.c1.psi.view()])?;

        super::heatmap::plot_phase_heatmap(
            path.as_ref(),
            slice.axes,
            slice.components,
        )
    }

    /// Plots density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ and phase
    /// $\arg\psi(\mathbf{r})$ as heatmaps in the selected `slice` and saves the
    /// result as a PNG file at `path`.
    ///
    /// Uses the sampled coordinate nearest to the requested slice position.
    ///
    /// Returns an error if the slice position is not finite or lies outside
    /// the sampled grid, if `path` does not have a `.png` extension, or if
    /// plotting fails.
    pub fn plot_density_and_phase_slice(
        &mut self,
        path: impl AsRef<Path>,
        slice: Slice,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        let slice = slice.select(&self.grid, [self.comps.c1.psi.view()])?;

        super::heatmap::plot_density_and_phase_heatmap(
            path.as_ref(),
            slice.axes,
            slice.components,
        )
    }
}
