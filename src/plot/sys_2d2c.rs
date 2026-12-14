use std::path::Path;
use std::time::Duration;

use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System2D2C;

impl Condensate<System2D2C> {
    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap, with one panel
    /// per component, and saves the result as a PNG or SVG file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` or `.svg` extension
    /// or plotting fails.
    pub fn plot_density(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Plots each component's phase $\arg\psi_j(\mathbf{r})$ as a heatmap,
    /// with one panel per component, and saves the result as a PNG or SVG
    /// file at `path`.
    ///
    /// Returns an error if `path` does not have a `.png` or `.svg` extension
    /// or plotting fails.
    pub fn plot_phase(&mut self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.sync_cpu()?;

        super::heatmap::plot_phase_heatmap(
            path.as_ref(),
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ and phase
    /// $\arg\psi_j(\mathbf{r})$ as heatmaps, with one row per component, and
    /// saves the result as a PNG or SVG file at `path`.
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
            [self.comps.c1.psi.view(), self.comps.c2.psi.view()],
        )
    }

    /// Animates each component's recorded density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as side-by-side heatmaps
    /// in an MP4.
    ///
    /// Pass a `directory` containing `iterN_c1.bin` and `iterN_c2.bin`
    /// pairs and an `.mp4` output path. Frames are drawn in numeric iteration
    /// order. Each component's color scale uses its maximum density in each
    /// frame. The snapshots must use the same grid and physical domain as
    /// this condensate.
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
    /// Returns an error if no snapshots are found, a snapshot pair is
    /// incomplete, a snapshot is invalid or unreadable, or rendering or
    /// encoding fails.
    ///
    /// # Example
    ///
    /// Animate density from snapshots recorded during real-time evolution.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// # use supergross::{
    /// #     Condensate2D2C, CondensateConfig2D2C, EvolveMethod, MonitorConfig,
    /// #     MonitorInterval,
    /// # };
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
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
        super::animation::animate_density_heatmap::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            None,
        )
    }

    /// Animates each component's recorded phase $\arg\psi_j(\mathbf{r})$
    /// as side-by-side heatmaps in an MP4.
    ///
    /// Uses the same snapshot directory, grid, and frame delay conventions as
    /// [`animate_density()`](Self::animate_density).
    pub fn animate_phase(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
    ) -> Result<()> {
        super::animation::animate_phase_heatmap::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            None,
        )
    }

    /// Animates each component's recorded density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ and phase
    /// $\arg\psi_j(\mathbf{r})$ as heatmaps in an MP4, with one row per component.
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
    /// #     Condensate2D2C, CondensateConfig2D2C, EvolveMethod, MonitorConfig,
    /// #     MonitorInterval,
    /// # };
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate2D2C::new(CondensateConfig2D2C {
    /// #     grid_points_log2: (6, 6),
    /// #     lengths: (16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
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
        super::animation::animate_density_and_phase_heatmap::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            [("x", self.grid.x.pos.view()), ("y", self.grid.y.pos.view())],
            None,
        )
    }
}
