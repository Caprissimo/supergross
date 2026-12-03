use std::path::Path;

use ndarray::Axis;

use super::helpers::nearest_grid_index;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap in the $xy$ plane
    /// at the sampled $z$ nearest to the requested value. Saves one panel per
    /// component as a PNG file at `path`.
    ///
    /// Returns an error if $z$ is not finite or lies outside the sampled grid,
    /// if `path` does not have a `.png` extension, or if plotting fails.
    pub fn plot_density_slice_xy(
        &mut self,
        path: impl AsRef<Path>,
        z: f64,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        let index = nearest_grid_index("z", z, self.grid.z.pos.view())?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [
                self.comps.c1.psi.index_axis(Axis(2), index),
                self.comps.c2.psi.index_axis(Axis(2), index),
            ],
        )
    }

    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap in the $xz$ plane
    /// at the sampled $y$ nearest to the requested value. Saves one panel per
    /// component as a PNG file at `path`.
    ///
    /// Returns an error if $y$ is not finite or lies outside the sampled grid,
    /// if `path` does not have a `.png` extension, or if plotting fails.
    pub fn plot_density_slice_xz(
        &mut self,
        path: impl AsRef<Path>,
        y: f64,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        let index = nearest_grid_index("y", y, self.grid.y.pos.view())?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("z", self.grid.z.pos.view())],
            [
                self.comps.c1.psi.index_axis(Axis(1), index),
                self.comps.c2.psi.index_axis(Axis(1), index),
            ],
        )
    }

    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap in the $yz$ plane
    /// at the sampled $x$ nearest to the requested value. Saves one panel per
    /// component as a PNG file at `path`.
    ///
    /// Returns an error if $x$ is not finite or lies outside the sampled grid,
    /// if `path` does not have a `.png` extension, or if plotting fails.
    pub fn plot_density_slice_yz(
        &mut self,
        path: impl AsRef<Path>,
        x: f64,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        let index = nearest_grid_index("x", x, self.grid.x.pos.view())?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("y", self.grid.y.pos.view()), ("z", self.grid.z.pos.view())],
            [
                self.comps.c1.psi.index_axis(Axis(0), index),
                self.comps.c2.psi.index_axis(Axis(0), index),
            ],
        )
    }
}
