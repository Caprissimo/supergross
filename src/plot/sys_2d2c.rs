use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }
}
