use std::path::Path;
use std::time::Duration;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System1D1C;

impl Condensate<System1D1C> {
    /// Plots the density $n(x) = |\psi(x)|^2$ against position $x$ and saves
    /// the result as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::curve::plot_density_curve(
            path.as_ref(),
            ("x", self.grid.x.pos.view()),
            [self.comps.c1.psi.view()],
        )
    }

    /// Plots the phase $\arg\psi(x)$ against position $x$ and saves the result
    /// as a PNG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` extension or plotting
    /// fails.
    pub fn plot_phase(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::curve::plot_phase_curve(
            path.as_ref(),
            ("x", self.grid.x.pos.view()),
            [self.comps.c1.psi.view()],
        )
    }

    /// Plots density $n(x) = |\psi(x)|^2$ and phase $\arg\psi(x)$ against
    /// position $x$ in separate panels and saves the result as a PNG file at
    /// `path`.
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
            [self.comps.c1.psi.view()],
        )
    }

    /// Animates the recorded density $n(x) = |\psi(x)|^2$ as an MP4.
    ///
    /// Pass a `directory` containing `iterN.bin` snapshots and an `.mp4`
    /// output `path`. Frames are drawn in numeric iteration order. The density
    /// axis scales to the maximum density in each frame. The snapshots must
    /// use the same grid and physical domain as this condensate.
    ///
    /// Encoding requires `ffmpeg` on `PATH` with the `libx264` encoder. The
    /// frame delay is rounded to the nearest millisecond and limited to the
    /// range from 1 ms to 655.35 seconds.
    ///
    /// Returns an error if no snapshots are found, a snapshot is invalid or
    /// unreadable, or rendering or encoding fails.
    pub fn animate_density(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_density_curve::<1>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            ("x", self.grid.x.pos.view()),
        )
    }

    /// Animates the recorded phase $\arg\psi(x)$ as an MP4.
    ///
    /// Uses the same snapshot directory, grid, and frame delay conventions as
    /// [`animate_density()`](Self::animate_density).
    pub fn animate_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_phase_curve::<1>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            ("x", self.grid.x.pos.view()),
        )
    }

    /// Animates the recorded density $n(x) = |\psi(x)|^2$ and phase
    /// $\arg\psi(x)$ side by side as an MP4.
    ///
    /// Uses the same snapshot directory, grid, density scale, and frame delay as
    /// [`animate_density()`](Self::animate_density).
    pub fn animate_density_and_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_density_and_phase_curve::<1>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            ("x", self.grid.x.pos.view()),
        )
    }
}
