use std::fmt;

use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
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
/// Every field defaults to [`MonitorInterval::Never`].
///
/// `print_custom`, `print_observables`, and `record_observables` compute the
/// full set of observables whenever due, including residuals. If several are
/// due on the same iteration, they share one calculation. `print_progress`
/// does not compute observables. Frequent observable calculations can
/// noticeably increase runtime.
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
}

impl MonitorConfig {
    pub(crate) fn validate(self) -> Result<()> {
        self.print_progress.validate("monitor.print_progress")?;
        self.print_custom.validate("monitor.print_custom")?;
        self.print_observables
            .validate("monitor.print_observables")?;
        self.record_observables
            .validate("monitor.record_observables")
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
    formatter: Box<dyn Fn(&I, &O) -> String + Send + Sync>,
}

impl<S: System> Condensate<S> {
    /// Configures monitoring for subsequent ground-state runs.
    ///
    /// Replaces any existing ground-state monitor and its records. Returns an
    /// error if an `EveryNIterations` interval is zero.
    pub fn set_ground_state_monitor(
        &mut self,
        config: MonitorConfig,
    ) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        config.validate()?;
        self.ground_state_monitor = Some(Monitor::new(config));

        Ok(())
    }

    /// Removes the ground-state monitor and its records.
    pub fn clear_ground_state_monitor(&mut self) {
        self.ground_state_monitor = None;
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
    /// condensate.set_ground_state_monitor(MonitorConfig {
    ///     print_custom: MonitorInterval::EveryNIterations(10),
    ///     ..Default::default()
    /// })?;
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
    pub fn set_evolve_monitor(&mut self, config: MonitorConfig) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        config.validate()?;
        self.evolve_monitor = Some(Monitor::new(config));

        Ok(())
    }

    /// Removes the evolve monitor and its records.
    pub fn clear_evolve_monitor(&mut self) {
        self.evolve_monitor = None;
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
    /// condensate.set_evolve_monitor(MonitorConfig {
    ///     print_custom: MonitorInterval::EveryNIterations(10),
    ///     ..Default::default()
    /// })?;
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
    ) -> Result<()> {
        let observables = match self.ground_state_monitor.as_ref() {
            Some(monitor) if monitor.needs_observables(iter) => {
                Some(compute_observables(self)?)
            }
            _ => None,
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.observe(
                iter,
                GroundStateInfo {
                    iter,
                    max_iter,
                    time: self.imaginary_time,
                    dt,
                },
                observables,
            );
        }

        Ok(())
    }

    pub(crate) fn monitor_evolve(
        &mut self,
        iter: usize,
        num_iter: usize,
        compute_observables: impl FnOnce(&mut Self) -> Result<Observables<S>>,
    ) -> Result<()> {
        let observables = match self.evolve_monitor.as_ref() {
            Some(monitor) if monitor.needs_observables(iter) => {
                Some(compute_observables(self)?)
            }
            _ => None,
        };

        if let Some(monitor) = self.evolve_monitor.as_mut() {
            monitor.observe(
                iter,
                EvolveInfo {
                    iter,
                    num_iter,
                    time: self.real_time,
                },
                observables,
            );
        }

        Ok(())
    }
}

fn default_formatter<I, O: fmt::Display>(_: &I, observables: &O) -> String {
    observables.to_string()
}

impl<I: 'static, O: fmt::Display + 'static> Monitor<I, O> {
    pub(crate) fn new(config: MonitorConfig) -> Self {
        Self {
            config,
            records: Vec::new(),
            formatter: Box::new(default_formatter::<I, O>),
        }
    }
}

impl<I, O> Monitor<I, O> {
    pub(crate) fn start_run(&mut self) {
        self.records.clear();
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
    ) where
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
    }
}
