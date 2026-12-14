use std::path::Path;
use std::time::Duration;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D1C;

impl Condensate<System2D1C> {
    /// Plots the density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ as a heatmap
    /// and saves the result as a PNG or SVG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` or `.svg` extension
    /// or plotting fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view()],
        )
    }

    /// Plots the phase $\arg\psi(\mathbf{r})$ as a heatmap and saves the
    /// result as a PNG or SVG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` or `.svg` extension
    /// or plotting fails.
    pub fn plot_phase(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_phase_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view()],
        )
    }

    /// Plots density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$ and phase
    /// $\arg\psi(\mathbf{r})$ as heatmaps and saves the result as a PNG or
    /// SVG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` or `.svg` extension
    /// or plotting fails.
    pub fn plot_density_and_phase(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_density_and_phase_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view()],
        )
    }

    /// Animates the recorded density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$
    /// as a heatmap and saves the result as an MP4.
    ///
    /// Pass a `directory` containing `iterN.bin` snapshots and an `.mp4`
    /// output `path`. Frames are drawn in numeric iteration order. The color
    /// scale uses the maximum density in each frame. The snapshots must use
    /// the same grid and physical domain as this condensate.
    ///
    /// Encoding requires `ffmpeg` on `PATH` with the `libx264` encoder. The
    /// frame delay is rounded to the nearest millisecond and limited to the
    /// range from 1 ms to 655.35 seconds.
    ///
    /// To record data during propagation that can be animated, enable
    /// [`MonitorConfig::record_order_parameter`](crate::MonitorConfig::record_order_parameter).
    /// The resulting directory can be obtained with
    /// [`last_ground_state_recording_dir()`](Self::last_ground_state_recording_dir)
    /// or [`last_evolve_recording_dir()`](Self::last_evolve_recording_dir).
    ///
    /// Returns an error if no snapshots are found, a snapshot is invalid or
    /// unreadable, or rendering or encoding fails.
    ///
    /// # Example
    ///
    /// Animate density from snapshots recorded during real-time evolution.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// # use supergross::{
    /// #     Condensate2D1C, CondensateConfig2D1C, EvolveMethod, MonitorConfig,
    /// #     MonitorInterval,
    /// # };
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D1C::new(CondensateConfig2D1C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// # let mut monitor = MonitorConfig::default();
    /// # monitor.record_order_parameter = MonitorInterval::EveryNIterations(1);
    /// # condensate.set_evolve_monitor(monitor)?;
    /// # condensate.set_evolve_method(EvolveMethod::SplitStepFourier2Cpu {
    /// #     dt: 1.0e-2,
    /// #     num_iter: 2,
    /// # })?;
    /// # condensate.evolve()?;
    /// condensate.animate_density(
    ///     condensate.last_evolve_recording_dir().unwrap(),
    ///     "density.mp4",
    ///     Duration::from_millis(50),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn animate_density(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_density_heatmap::<1>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            None,
        )
    }

    /// Animates the recorded phase $\arg\psi(\mathbf{r})$ as a heatmap and
    /// saves the result as an MP4.
    ///
    /// Uses the same snapshot directory, grid, and frame delay conventions as
    /// [`animate_density()`](Self::animate_density).
    pub fn animate_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_phase_heatmap::<1>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            None,
        )
    }

    /// Animates the recorded density $n(\mathbf{r}) = |\psi(\mathbf{r})|^2$
    /// and phase $\arg\psi(\mathbf{r})$ as side-by-side heatmaps in an MP4.
    ///
    /// Uses the same snapshot directory, grid, density scale, and frame delay as
    /// [`animate_density()`](Self::animate_density).
    ///
    /// To record data during propagation that can be animated, enable
    /// [`MonitorConfig::record_order_parameter`](crate::MonitorConfig::record_order_parameter).
    /// The resulting directory can be obtained with
    /// [`last_ground_state_recording_dir()`](Self::last_ground_state_recording_dir)
    /// or [`last_evolve_recording_dir()`](Self::last_evolve_recording_dir).
    ///
    /// # Example
    ///
    /// Animate density and phase from snapshots recorded during real-time
    /// evolution.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// # use supergross::{
    /// #     Condensate2D1C, CondensateConfig2D1C, EvolveMethod, MonitorConfig,
    /// #     MonitorInterval,
    /// # };
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D1C::new(CondensateConfig2D1C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// # let mut monitor = MonitorConfig::default();
    /// # monitor.record_order_parameter = MonitorInterval::EveryNIterations(1);
    /// # condensate.set_evolve_monitor(monitor)?;
    /// # condensate.set_evolve_method(EvolveMethod::SplitStepFourier2Cpu {
    /// #     dt: 1.0e-2,
    /// #     num_iter: 2,
    /// # })?;
    /// # condensate.evolve()?;
    /// condensate.animate_density_and_phase(
    ///     condensate.last_evolve_recording_dir().unwrap(),
    ///     "density_and_phase.mp4",
    ///     Duration::from_millis(50),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn animate_density_and_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_density_and_phase_heatmap::<1>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            None,
        )
    }
}
