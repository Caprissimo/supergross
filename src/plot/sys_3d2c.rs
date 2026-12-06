use std::path::Path;

use super::Slice;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap in the selected
    /// `slice`, with one panel per component, and saves the result as a PNG
    /// file at `path`.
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

        let slice = slice.select(
            &self.grid,
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            slice.axes,
            slice.components,
        )
    }

    /// Plots each component's phase $\arg\psi_j(\mathbf{r})$ as a heatmap in
    /// the selected `slice`, with one panel per component, and saves the result
    /// as a PNG file at `path`.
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

        let slice = slice.select(
            &self.grid,
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )?;

        super::heatmap::plot_phase_heatmap(
            path.as_ref(),
            slice.axes,
            slice.components,
        )
    }

    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ and phase
    /// $\arg\psi_j(\mathbf{r})$ as heatmaps in the selected `slice`, with one
    /// row per component, and saves the result as a PNG file at `path`.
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

        let slice = slice.select(
            &self.grid,
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )?;

        super::heatmap::plot_density_and_phase_heatmap(
            path.as_ref(),
            slice.axes,
            slice.components,
        )
    }
}
