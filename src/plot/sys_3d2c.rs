use std::path::Path;

use ndarray::Axis;

use super::helpers::nearest_grid_index;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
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
