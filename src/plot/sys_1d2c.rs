use std::path::Path;
use std::time::Duration;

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

    /// Animates each component's recorded density $n_j(x) = |\psi_j(x)|^2$
    /// side by side as an MP4.
    ///
    /// Pass a `directory` containing `iterN_c1.bin` and `iterN_c2.bin`
    /// pairs and an `.mp4` output path. Frames are drawn in numeric iteration
    /// order. Each component's density axis scales to its maximum density
    /// in each frame. The snapshots must use the same grid and physical
    /// domain as this condensate.
    ///
    /// Encoding requires `ffmpeg` on `PATH` with the `libx264` encoder. The
    /// frame delay is rounded to the nearest millisecond and limited to the
    /// range from 1 ms to 655.35 seconds.
    ///
    /// Returns an error if no snapshots are found, a snapshot pair is
    /// incomplete, a snapshot is invalid or unreadable, or rendering or
    /// encoding fails.
    pub fn animate_density(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_density_curve::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            ("x", self.grid.x.pos.view()),
        )
    }

    /// Animates each component's recorded phase $\arg\psi_j(x)$ side by side
    /// as an MP4.
    ///
    /// Uses the same snapshot directory, grid, and frame delay conventions as
    /// [`animate_density()`](Self::animate_density).
    pub fn animate_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_phase_curve::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            ("x", self.grid.x.pos.view()),
        )
    }

    /// Animates each component's recorded density $n_j(x) = |\psi_j(x)|^2$
    /// and phase $\arg\psi_j(x)$ as an MP4, with one row per component.
    ///
    /// Uses the same snapshot directory, grid, density scale, and frame delay as
    /// [`animate_density()`](Self::animate_density).
    pub fn animate_density_and_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_density_and_phase_curve::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            ("x", self.grid.x.pos.view()),
        )
    }
}
