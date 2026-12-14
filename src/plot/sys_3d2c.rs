use std::path::Path;
use std::time::Duration;

use super::Slice;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System3D2C;

impl Condensate<System3D2C> {
    /// Plots each component's density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as a heatmap in the selected
    /// `slice`, with one panel per component, and saves the result as a PNG
    /// or SVG file at `path`.
    ///
    /// Uses the sampled coordinate nearest to the requested slice position.
    ///
    /// Returns an error if the slice position is not finite or lies outside
    /// the sampled grid, if `path` does not have a `.png` or `.svg`
    /// extension, or if plotting fails.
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
    /// as a PNG or SVG file at `path`.
    ///
    /// Uses the sampled coordinate nearest to the requested slice position.
    ///
    /// Returns an error if the slice position is not finite or lies outside
    /// the sampled grid, if `path` does not have a `.png` or `.svg`
    /// extension, or if plotting fails.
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
    /// row per component, and saves the result as a PNG or SVG file at
    /// `path`.
    ///
    /// Uses the sampled coordinate nearest to the requested slice position.
    ///
    /// Returns an error if the slice position is not finite or lies outside
    /// the sampled grid, if `path` does not have a `.png` or `.svg`
    /// extension, or if plotting fails.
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

    /// Animates each component's recorded density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ as side-by-side heatmaps
    /// in the selected plane and saves the result as an MP4.
    ///
    /// Pass a `directory` containing `iterN_c1.bin` and `iterN_c2.bin`
    /// pairs and an `.mp4` output `path`. Frames are drawn in numeric iteration
    /// order. Each component's color scale uses its maximum density on the
    /// selected plane in each frame. The snapshots must use the same grid and
    /// physical domain as this condensate.
    ///
    /// Pass `None` for two-dimensional input data. Configure the recorded plane
    /// with [`set_slice`](Self::set_slice) so that it matches the data.
    ///
    /// Pass `Some(slice)` for three-dimensional input data. Each frame uses
    /// the sampled plane nearest to the requested coordinate, independently of
    /// [`set_slice`](Self::set_slice).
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
    /// Returns an error if the required slice is missing or invalid, no snapshots
    /// are found, a snapshot pair is incomplete, a snapshot is invalid or unreadable,
    /// `path` lacks the `.mp4` extension, or rendering or encoding fails.
    ///
    /// # Example
    ///
    /// Animate density from two-dimensional snapshots recorded during
    /// real-time evolution.
    /// Set the recorded plane with [`set_slice`](Self::set_slice) before evolving,
    /// then pass `None` to use that plane.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// # use supergross::{
    /// #     Condensate3D2C, CondensateConfig3D2C, EvolveMethod, MonitorConfig,
    /// #     MonitorInterval, Slice,
    /// # };
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// # condensate.set_slice(Slice::Xy { z: 0.0 })?;
    /// # let mut monitor = MonitorConfig::default();
    /// # monitor.record_order_parameter = MonitorInterval::EveryNIterations(1);
    /// # condensate.set_evolve_monitor(monitor)?;
    /// # condensate.set_evolve_method(EvolveMethod::SplitStepFourier2Cpu {
    /// #     dt: 1.0e-2,
    /// #     num_iter: 2,
    /// # })?;
    /// # condensate.evolve()?;
    /// condensate.animate_density_slice(
    ///     condensate.last_evolve_recording_dir().unwrap(),
    ///     "density.mp4",
    ///     Duration::from_millis(50),
    ///     None,
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn animate_density_slice(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
        slice: Option<Slice>,
    ) -> Result<()> {
        let (axes, volume) = self.animation_plane(slice)?;
        super::animation::animate_density_heatmap::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            axes,
            volume,
        )
    }

    /// Animates each component's recorded phase $\arg\psi_j(\mathbf{r})$
    /// as side-by-side heatmaps in the selected plane and saves the result as an MP4.
    ///
    /// Pass `None` for two-dimensional input data. Configure the recorded plane
    /// with [`set_slice`](Self::set_slice) so that it matches the data.
    ///
    /// Pass `Some(slice)` for three-dimensional input data. Each frame uses
    /// the sampled plane nearest to the requested coordinate, independently of
    /// [`set_slice`](Self::set_slice).
    ///
    /// The grid, snapshot directory, and frame delay follow the
    /// conventions of [`animate_density_slice`](Self::animate_density_slice).
    pub fn animate_phase_slice(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
        slice: Option<Slice>,
    ) -> Result<()> {
        let (axes, volume) = self.animation_plane(slice)?;
        super::animation::animate_phase_heatmap::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            axes,
            volume,
        )
    }

    /// Animates each component's recorded density
    /// $n_j(\mathbf{r}) = |\psi_j(\mathbf{r})|^2$ and phase
    /// $\arg\psi_j(\mathbf{r})$ as heatmaps in the selected plane, with one
    /// row per component, and saves the result as an MP4.
    ///
    /// Pass `None` for two-dimensional input data. Configure the recorded plane
    /// with [`set_slice`](Self::set_slice) so that it matches the data.
    ///
    /// Pass `Some(slice)` for three-dimensional input data. Each frame uses
    /// the sampled plane nearest to the requested coordinate, independently of
    /// [`set_slice`](Self::set_slice).
    ///
    /// The grid, snapshot directory, density scale, and frame delay follow the
    /// conventions of [`animate_density_slice`](Self::animate_density_slice).
    ///
    /// To record data during propagation that can be animated, enable
    /// [`MonitorConfig::record_order_parameter`](crate::MonitorConfig::record_order_parameter).
    /// The resulting directory can be obtained with
    /// [`last_ground_state_recording_dir()`](Self::last_ground_state_recording_dir)
    /// or [`last_evolve_recording_dir()`](Self::last_evolve_recording_dir).
    ///
    /// # Example
    ///
    /// Animate density and phase from two-dimensional snapshots recorded
    /// during real-time evolution.
    /// Set the recorded plane with [`set_slice`](Self::set_slice) before evolving,
    /// then pass `None` to use that plane.
    ///
    /// ```no_run
    /// use std::time::Duration;
    /// # use supergross::{
    /// #     Condensate3D2C, CondensateConfig3D2C, EvolveMethod, MonitorConfig,
    /// #     MonitorInterval, Slice,
    /// # };
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
    /// #     grid_points_log2: (6, 6, 6),
    /// #     lengths: (16.0, 16.0, 16.0),
    /// #     normalization: (1.0, 1.0),
    /// #     mass: (1.0, 1.0),
    /// # })?;
    /// # condensate.set_slice(Slice::Xy { z: 0.0 })?;
    /// # let mut monitor = MonitorConfig::default();
    /// # monitor.record_order_parameter = MonitorInterval::EveryNIterations(1);
    /// # condensate.set_evolve_monitor(monitor)?;
    /// # condensate.set_evolve_method(EvolveMethod::SplitStepFourier2Cpu {
    /// #     dt: 1.0e-2,
    /// #     num_iter: 2,
    /// # })?;
    /// # condensate.evolve()?;
    /// condensate.animate_density_and_phase_slice(
    ///     condensate.last_evolve_recording_dir().unwrap(),
    ///     "density_and_phase.mp4",
    ///     Duration::from_millis(50),
    ///     None,
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn animate_density_and_phase_slice(
        &self,
        directory: impl AsRef<Path>,
        path: impl AsRef<Path>,
        frame_delay: Duration,
        slice: Option<Slice>,
    ) -> Result<()> {
        let (axes, volume) = self.animation_plane(slice)?;
        super::animation::animate_density_and_phase_heatmap::<2>(
            directory.as_ref(),
            path.as_ref(),
            frame_delay,
            axes,
            volume,
        )
    }
}
