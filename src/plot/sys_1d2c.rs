use std::path::Path;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D2C;

impl Condensate<System1D2C> {
    /// Plots each component's density $n_j(x) = |\psi_j(x)|^2$ against position
    /// $x$, with one panel per component, and saves the result as a PNG file at
    /// `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::curve::plot_density_curve(
            path.as_ref(),
            ("x", self.grid.x.pos.view()),
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Plots each component's phase $\arg\psi_j(x)$ against position $x$, with
    /// one panel per component, and saves the result as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_phase(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::curve::plot_phase_curve(
            path.as_ref(),
            ("x", self.grid.x.pos.view()),
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Plots each component's density $n_j(x) = |\psi_j(x)|^2$ and phase
    /// $\arg\psi_j(x)$ against position $x$, with one row per component, and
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

        super::curve::plot_density_and_phase_curve(
            path.as_ref(),
            ("x", self.grid.x.pos.view()),
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }
}
