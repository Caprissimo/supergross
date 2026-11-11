use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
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
