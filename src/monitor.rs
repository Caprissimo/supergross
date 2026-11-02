use std::fmt;

use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::observables::Observables;
use crate::system::System;
use crate::validation::positive_usize;

#[derive(Debug, Default, Clone, Copy)]
pub enum MonitorInterval {
    #[default]
    Never,
    EveryIterations(usize),
}

impl MonitorInterval {
    fn is_due(self, iteration: usize) -> bool {
        match self {
            Self::Never => false,
            Self::EveryIterations(interval) => {
                iteration.is_multiple_of(interval)
            }
        }
    }

    fn validate(self, name: &'static str) -> Result<()> {
        match self {
            Self::Never => Ok(()),
            Self::EveryIterations(interval) => positive_usize(name, interval),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MonitorConfig {
    pub print_progress: MonitorInterval,
    pub print_custom: MonitorInterval,
    pub print_observables: MonitorInterval,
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
pub struct GroundStateInfo {
    pub iteration: usize,
    pub max_iterations: usize,
    pub time: f64,
    pub dt: f64,
}

impl fmt::Display for GroundStateInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let width = 2
            * (self.max_iterations.checked_ilog10().unwrap_or(0) as usize + 1)
            + 2;
        let progress = format!("{}/{},", self.iteration, self.max_iterations);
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
pub struct Record<I, O> {
    pub info: I,
    pub observables: O,
}

pub(crate) struct Monitor<I, O> {
    config: MonitorConfig,
    records: Vec<Record<I, O>>,
    formatter: Box<dyn Fn(&I, &O) -> String + Send + Sync>,
}

impl<S: System> Condensate<S> {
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

    pub fn clear_ground_state_monitor(&mut self) {
        self.ground_state_monitor = None;
    }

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
            .ok_or(SupergrossError::GroundStateMonitorNotSet)?;
        monitor.formatter = Box::new(formatter);

        Ok(())
    }

    pub fn clear_ground_state_formatter(&mut self) -> Result<()>
    where
        Observables<S>: fmt::Display + 'static,
    {
        let monitor = self
            .ground_state_monitor
            .as_mut()
            .ok_or(SupergrossError::GroundStateMonitorNotSet)?;
        monitor.formatter =
            Box::new(default_formatter::<GroundStateInfo, Observables<S>>);

        Ok(())
    }

    pub fn ground_state_records(
        &self,
    ) -> &[Record<GroundStateInfo, Observables<S>>] {
        self.ground_state_monitor
            .as_ref()
            .map(|monitor| monitor.records.as_slice())
            .unwrap_or_default()
    }

    pub fn take_ground_state_records(
        &mut self,
    ) -> Vec<Record<GroundStateInfo, Observables<S>>> {
        self.ground_state_monitor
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
        iteration: usize,
        max_iterations: usize,
        dt: f64,
        compute_observables: impl FnOnce(&mut Self) -> Result<Observables<S>>,
    ) -> Result<()> {
        let observables = match self.ground_state_monitor.as_ref() {
            Some(monitor) if monitor.needs_observables(iteration) => {
                Some(compute_observables(self)?)
            }
            _ => None,
        };

        if let Some(monitor) = self.ground_state_monitor.as_mut() {
            monitor.observe(
                iteration,
                GroundStateInfo {
                    iteration,
                    max_iterations,
                    time: self.imaginary_time,
                    dt,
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

    pub(crate) fn needs_observables(&self, iteration: usize) -> bool {
        self.config.print_custom.is_due(iteration)
            || self.config.print_observables.is_due(iteration)
            || self.config.record_observables.is_due(iteration)
    }

    pub(crate) fn observe(
        &mut self,
        iteration: usize,
        info: I,
        observables: Option<O>,
    ) where
        I: fmt::Display,
        O: fmt::Display,
    {
        if self.config.print_progress.is_due(iteration) {
            println!("{info}");
        }

        if let Some(observables) = observables {
            if self.config.print_custom.is_due(iteration) {
                println!("{}", (self.formatter)(&info, &observables));
            }
            if self.config.print_observables.is_due(iteration) {
                println!("{observables}");
            }
            if self.config.record_observables.is_due(iteration) {
                self.records.push(Record { info, observables });
            }
        }
    }
}
