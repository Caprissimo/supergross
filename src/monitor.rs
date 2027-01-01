use std::path::{Path, PathBuf};
use std::{fmt, fs, io};

use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::io::WriteSnapshot;
use crate::observables::Observables;
use crate::system::System;
use crate::validation::positive_usize;

#[derive(Debug, Default, Clone, Copy)]
/// How often a monitor action runs.
pub enum MonitorInterval {
    #[default]
    /// Do not run the action.
    Never,
    /// Run at iteration zero and every `n` iterations thereafter. `n` must be positive.
    EveryNIterations(usize),
}

impl MonitorInterval {
    fn is_due(self, iter: usize) -> bool {
        match self {
            Self::Never => false,
            Self::EveryNIterations(interval) => iter.is_multiple_of(interval),
        }
    }

    fn validate(self, name: &'static str) -> Result<()> {
        match self {
            Self::Never => Ok(()),
            Self::EveryNIterations(interval) => positive_usize(name, interval),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
/// Controls printing and recording during iteration-based ground-state computation or
/// evolve propagation.
///
/// All monitor actions are disabled by default. Create a config with
/// `MonitorConfig::default()`, then assign the desired intervals to its fields.
///
/// `print_custom`, `print_observables`, and `record_observables` compute the
/// full set of observables whenever due, including residuals. If several are
/// due on the same iteration, they share one calculation. `print_progress`
/// does not compute observables. Frequent observable calculations can
/// noticeably increase runtime.
#[non_exhaustive]
pub struct MonitorConfig {
    /// Print the iteration information.
    pub print_progress: MonitorInterval,
    /// Print the output of the formatter set with
    /// [`Condensate::set_ground_state_formatter`] or
    /// [`Condensate::set_evolve_formatter`].
    /// The full set of observables is computed even if the formatter uses only
    /// one value.
    pub print_custom: MonitorInterval,
    /// Print the observables associated with the system.
    pub print_observables: MonitorInterval,
    /// Store the iteration information and observables as a [`Record`].
    pub record_observables: MonitorInterval,
    /// Write the order parameter to disk.
    ///
    /// **WARNING: this may result in a lot of data being written!**
    /// Each snapshot uses 16 bytes per grid point per component, and
    /// frequent polling for large grid sizes may thus fill your disk!
    ///
    /// When enabled, each solver call creates a fresh data directory under the
    /// configured parent path, which defaults to `.`. Ground-state runs use
    /// `ground-state-data-0001` and evolve runs use `evolve-data-0001`.
    /// Each run starts at `0001` and skips occupied names until it can
    /// create a directory.
    ///
    /// Change the parent path with [`Condensate::set_ground_state_recording_path`]
    /// or [`Condensate::set_evolve_recording_path`]. Retrieve the last used actual
    /// directory with [`Condensate::last_ground_state_recording_dir`] or
    /// [`Condensate::last_evolve_recording_dir`].
    ///
    /// For 3D systems, monitors record the full volume by default.
    /// Call `set_slice` on the condensate to reduce the recorded data to
    /// a single plane. Call `clear_slice` to restore full-volume recording.
    ///
    /// Snapshots use the [binary order parameter format](crate::Condensate1D1C::write_order_parameter).
    /// Iteration `N` is
    /// written to `iterN.bin` for one component or to `iterN_c1.bin` and
    /// `iterN_c2.bin` for two components. A write error stops the solver and
    /// may leave a partial snapshot.
    pub record_order_parameter: MonitorInterval,
}

impl MonitorConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        self.print_progress.validate("monitor.print_progress")?;
        self.print_custom.validate("monitor.print_custom")?;
        self.print_observables
            .validate("monitor.print_observables")?;
        self.record_observables
            .validate("monitor.record_observables")?;
        self.record_order_parameter
            .validate("monitor.record_order_parameter")
    }
}

#[derive(Debug, Clone, Copy)]
/// Iteration information for a ground-state monitor.
pub struct GroundStateInfo {
    /// Current iteration, starting at zero.
    pub iter: usize,
    /// Iteration limit for this run.
    pub max_iter: usize,
    /// Current imaginary time.
    pub time: f64,
    /// Current imaginary-time step size.
    pub dt: f64,
}

impl fmt::Display for GroundStateInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let width =
            2 * (self.max_iter.checked_ilog10().unwrap_or(0) as usize + 1) + 2;
        let progress = format!("{}/{},", self.iter, self.max_iter);
        let sign = if self.time.is_sign_negative() {
            ""
        } else {
            " "
        };
        write!(
            f,
            "{progress:<width$} time ={sign}{:.6e}, dt = {:.6e}",
            self.time, self.dt,
        )
    }
}

#[derive(Debug, Clone, Copy)]
/// Iteration information for an evolve monitor.
pub struct EvolveInfo {
    /// Current iteration, starting at zero.
    pub iter: usize,
    /// Number of iterations in this run.
    pub num_iter: usize,
    /// Current real time.
    pub time: f64,
}

impl fmt::Display for EvolveInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let width =
            2 * (self.num_iter.checked_ilog10().unwrap_or(0) as usize + 1) + 2;
        let progress = format!("{}/{},", self.iter, self.num_iter);
        let sign = if self.time.is_sign_negative() {
            ""
        } else {
            " "
        };
        write!(f, "{progress:<width$} time ={sign}{:.6e}", self.time)
    }
}

#[derive(Debug, Clone, Copy)]
/// A monitor sample containing iteration information and observables.
pub struct Record<I, O> {
    /// Iteration information: [`GroundStateInfo`] or [`EvolveInfo`],
    /// depending on the monitor.
    pub info: I,
    /// The system's [`Observables`] at this iteration.
    pub observables: O,
}

pub(crate) struct Monitor<I, O> {
    config: MonitorConfig,
    records: Vec<Record<I, O>>,
    #[expect(clippy::type_complexity)]
    formatter: Box<dyn Fn(&I, &O) -> String + Send + Sync>,
    recording_prefix: &'static str,
    recording_dir: Option<PathBuf>,
    recording_path: PathBuf,
}

impl<S: System> Condensate<S> {
    /// Configures monitoring for subsequent ground-state runs.
    ///
    /// Replaces any existing ground-state monitor and its records. Returns an
    /// error if an `EveryNIterations` interval is zero.
    ///
    /// # Example
    ///
    /// Print progress at iteration zero and every 100 iterations thereafter.
    ///
    /// ```no_run
    /// use supergross::{MonitorConfig, MonitorInterval};
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 10.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let mut monitor = MonitorConfig::default();
    /// monitor.print_progress = MonitorInterval::EveryNIterations(100);
    /// condensate.set_ground_state_monitor(monitor)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_ground_state_monitor(
        &mut self,
        config: MonitorConfig,
    ) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        config.validate()?;
        self.ground_state_monitor =
            Some(Monitor::new(config, "ground-state-data"));

        Ok(())
    }

    /// Removes the ground-state monitor and its records.
    pub fn clear_ground_state_monitor(&mut self) {
        self.ground_state_monitor = None;
    }

    /// Sets the directory for ground-state snapshot directories.
    ///
    /// [`MonitorConfig::record_order_parameter`] controls the snapshot interval
    /// for the monitor.
    ///
    /// Defaults to `.` when the monitor is configured. Replacing the monitor
    /// resets the path.
    ///
    /// Returns an error if no ground-state monitor is configured.
    pub fn set_ground_state_recording_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        let monitor = self
            .ground_state_monitor
            .as_mut()
            .ok_or(SuperGrossError::GroundStateMonitorNotSet)?;
        monitor.recording_path = path.as_ref().to_path_buf();

        Ok(())
    }

    /// Returns the snapshot directory created for the latest ground-state run.
    ///
    /// See [`MonitorConfig::record_order_parameter`] for directory naming.
    ///
    /// Returns `None` if the current monitor has created no directory for its
    /// latest run.
    pub fn last_ground_state_recording_dir(&self) -> Option<&Path> {
        self.ground_state_monitor.as_ref()?.recording_dir.as_deref()
    }

    /// Sets the formatter used by `MonitorConfig::print_custom` during
    /// ground-state runs.
    ///
    /// Returns an error if no ground-state monitor is configured.
    ///
    /// # Example
    ///
    /// Print the iteration and total energy every ten iterations:
    ///
    /// ```no_run
    /// use supergross::{MonitorConfig, MonitorInterval};
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 10.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let mut monitor = MonitorConfig::default();
    /// monitor.print_custom = MonitorInterval::EveryNIterations(10);
    /// condensate.set_ground_state_monitor(monitor)?;
    /// condensate.set_ground_state_formatter(|info, observables| {
    ///     format!("iteration {}: total energy = {}", info.iter, observables.total_energy)
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_ground_state_formatter(
        &mut self,
        formatter: impl Fn(&GroundStateInfo, &Observables<S>) -> String
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        let monitor = self
            .ground_state_monitor
            .as_mut()
            .ok_or(SuperGrossError::GroundStateMonitorNotSet)?;
        monitor.formatter = Box::new(formatter);

        Ok(())
    }

    /// Restores the default ground-state formatter, which prints the observables.
    ///
    /// Returns an error if no ground-state monitor is configured.
    pub fn clear_ground_state_formatter(&mut self) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        let monitor = self
            .ground_state_monitor
            .as_mut()
            .ok_or(SuperGrossError::GroundStateMonitorNotSet)?;
        monitor.formatter =
            Box::new(default_formatter::<GroundStateInfo, Observables<S>>);

        Ok(())
    }

    /// Borrows the records from the current ground-state run.
    ///
    /// Returns an empty slice if no ground-state monitor is configured.
    pub fn ground_state_records(
        &self,
    ) -> &[Record<GroundStateInfo, Observables<S>>] {
        self.ground_state_monitor
            .as_ref()
            .map(|monitor| monitor.records.as_slice())
            .unwrap_or_default()
    }

    /// Removes and returns the records from the current ground-state run.
    ///
    /// Returns an empty vector if no ground-state monitor is configured.
    pub fn take_ground_state_records(
        &mut self,
    ) -> Vec<Record<GroundStateInfo, Observables<S>>> {
        self.ground_state_monitor
            .as_mut()
            .map(|monitor| std::mem::take(&mut monitor.records))
            .unwrap_or_default()
    }

    /// Configures monitoring for subsequent evolve runs.
    ///
    /// Replaces any existing evolve monitor and its records. Returns an
    /// error if an `EveryNIterations` interval is zero.
    ///
    /// # Example
    ///
    /// Print progress at iteration zero and every 100 iterations thereafter.
    ///
    /// ```no_run
    /// use supergross::{MonitorConfig, MonitorInterval};
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 10.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let mut monitor = MonitorConfig::default();
    /// monitor.print_progress = MonitorInterval::EveryNIterations(100);
    /// condensate.set_evolve_monitor(monitor)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_evolve_monitor(&mut self, config: MonitorConfig) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        config.validate()?;
        self.evolve_monitor = Some(Monitor::new(config, "evolve-data"));

        Ok(())
    }

    /// Removes the evolve monitor and its records.
    pub fn clear_evolve_monitor(&mut self) {
        self.evolve_monitor = None;
    }

    /// Sets the directory for evolve snapshot directories.
    ///
    /// [`MonitorConfig::record_order_parameter`] controls the snapshot interval
    /// for the monitor.
    ///
    /// Defaults to `.` when the monitor is configured. Replacing the monitor
    /// resets the path.
    ///
    /// Returns an error if no evolve monitor is configured.
    pub fn set_evolve_recording_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        let monitor = self
            .evolve_monitor
            .as_mut()
            .ok_or(SuperGrossError::EvolveMonitorNotSet)?;
        monitor.recording_path = path.as_ref().to_path_buf();

        Ok(())
    }

    /// Returns the snapshot directory created for the latest evolve run.
    ///
    /// See [`MonitorConfig::record_order_parameter`] for directory naming.
    ///
    /// Returns `None` if the current monitor has created no directory for its
    /// latest run.
    pub fn last_evolve_recording_dir(&self) -> Option<&Path> {
        self.evolve_monitor.as_ref()?.recording_dir.as_deref()
    }

    /// Sets the formatter used by `MonitorConfig::print_custom` during
    /// evolve runs.
    ///
    /// Returns an error if no evolve monitor is configured.
    ///
    /// # Example
    ///
    /// Print the iteration and total energy every ten iterations:
    ///
    /// ```no_run
    /// use supergross::{MonitorConfig, MonitorInterval};
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 10.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// let mut monitor = MonitorConfig::default();
    /// monitor.print_custom = MonitorInterval::EveryNIterations(10);
    /// condensate.set_evolve_monitor(monitor)?;
    /// condensate.set_evolve_formatter(|info, observables| {
    ///     format!("iteration {}: total energy = {}", info.iter, observables.total_energy)
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_evolve_formatter(
        &mut self,
        formatter: impl Fn(&EvolveInfo, &Observables<S>) -> String
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        let monitor = self
            .evolve_monitor
            .as_mut()
            .ok_or(SuperGrossError::EvolveMonitorNotSet)?;
        monitor.formatter = Box::new(formatter);

        Ok(())
    }

    /// Restores the default evolve formatter, which prints the observables.
    ///
    /// Returns an error if no evolve monitor is configured.
    pub fn clear_evolve_formatter(&mut self) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        let monitor = self
            .evolve_monitor
            .as_mut()
            .ok_or(SuperGrossError::EvolveMonitorNotSet)?;
        monitor.formatter =
            Box::new(default_formatter::<EvolveInfo, Observables<S>>);

        Ok(())
    }

    /// Borrows the records from the current evolve run.
    ///
    /// Returns an empty slice if no evolve monitor is configured.
    pub fn evolve_records(&self) -> &[Record<EvolveInfo, Observables<S>>] {
        self.evolve_monitor
            .as_ref()
            .map(|monitor| monitor.records.as_slice())
            .unwrap_or_default()
    }

    /// Removes and returns the records from the current evolve run.
    ///
    /// Returns an empty vector if no evolve monitor is configured.
    pub fn take_evolve_records(
        &mut self,
    ) -> Vec<Record<EvolveInfo, Observables<S>>> {
        self.evolve_monitor
            .as_mut()
            .map(|monitor| std::mem::take(&mut monitor.records))
            .unwrap_or_default()
    }
}

impl<S: System> Condensate<S>
where
    Observables<S>: fmt::Display,
{
    pub(crate) fn monitor_ground_state(
        &mut self,
        iter: usize,
        max_iter: usize,
        dt: f64,
        compute_observables: impl FnOnce(&mut Self) -> Result<Observables<S>>,
    ) -> Result<()>
    where
        Self: WriteSnapshot,
    {
        let observables = match self.ground_state_monitor.as_ref() {
            Some(monitor) if monitor.needs_observables(iter) => {
                Some(compute_observables(self)?)
            }
            _ => None,
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            let directory = monitor.observe(
                iter,
                GroundStateInfo {
                    iter,
                    max_iter,
                    time: self.imaginary_time,
                    dt,
                },
                observables,
            );
            if let Some(directory) = directory {
                self.write_snapshot(&directory, iter)?;
            }
        }

        Ok(())
    }

    pub(crate) fn monitor_evolve(
        &mut self,
        iter: usize,
        num_iter: usize,
        compute_observables: impl FnOnce(&mut Self) -> Result<Observables<S>>,
    ) -> Result<()>
    where
        Self: WriteSnapshot,
    {
        let observables = match self.evolve_monitor.as_ref() {
            Some(monitor) if monitor.needs_observables(iter) => {
                Some(compute_observables(self)?)
            }
            _ => None,
        };

        if let Some(monitor) = self.evolve_monitor.as_mut() {
            let directory = monitor.observe(
                iter,
                EvolveInfo {
                    iter,
                    num_iter,
                    time: self.real_time,
                },
                observables,
            );
            if let Some(directory) = directory {
                self.write_snapshot(&directory, iter)?;
            }
        }

        Ok(())
    }
}

fn default_formatter<I, O: fmt::Display>(_: &I, observables: &O) -> String {
    observables.to_string()
}

impl<I: 'static, O: fmt::Display + 'static> Monitor<I, O> {
    fn new(config: MonitorConfig, recording_prefix: &'static str) -> Self {
        Self {
            config,
            records: Vec::new(),
            formatter: Box::new(default_formatter::<I, O>),
            recording_prefix,
            recording_dir: None,
            recording_path: PathBuf::from("."),
        }
    }
}

impl<I, O> Monitor<I, O> {
    pub(crate) fn start_run(&mut self) -> Result<()> {
        self.records.clear();
        self.recording_dir = None;
        if self.config.record_order_parameter.is_due(0) {
            self.recording_dir = Some(self.create_recording_dir()?);
        }

        Ok(())
    }

    fn create_recording_dir(&self) -> io::Result<PathBuf> {
        fs::create_dir_all(&self.recording_path)?;
        for number in 1..=usize::MAX {
            let directory = self
                .recording_path
                .join(format!("{}-{number:04}", self.recording_prefix));
            match fs::create_dir(&directory) {
                Ok(()) => return Ok(directory),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }

        Err(io::Error::other("no recording directory numbers available"))
    }

    pub(crate) fn needs_observables(&self, iter: usize) -> bool {
        self.config.print_custom.is_due(iter)
            || self.config.print_observables.is_due(iter)
            || self.config.record_observables.is_due(iter)
    }

    pub(crate) fn observe(
        &mut self,
        iter: usize,
        info: I,
        observables: Option<O>,
    ) -> Option<PathBuf>
    where
        I: fmt::Display,
        O: fmt::Display,
    {
        if self.config.print_progress.is_due(iter) {
            println!("{info}");
        }

        if let Some(observables) = observables {
            if self.config.print_custom.is_due(iter) {
                println!("{}", (self.formatter)(&info, &observables));
            }
            if self.config.print_observables.is_due(iter) {
                println!("{observables}");
            }
            if self.config.record_observables.is_due(iter) {
                self.records.push(Record { info, observables });
            }
        }

        if self.config.record_order_parameter.is_due(iter) {
            self.recording_dir.clone()
        } else {
            None
        }
    }
}
