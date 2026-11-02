use std::fmt;

use crate::condensate::Condensate;
use crate::error::Result;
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
    pub print_observables: MonitorInterval,
    pub record_observables: MonitorInterval,
}

impl MonitorConfig {
    pub(crate) fn validate(self) -> Result<()> {
        self.print_progress.validate("monitor.print_progress")?;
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
        let width =
            self.max_iterations.checked_ilog10().unwrap_or(0) as usize + 1;
        let sign = if self.time.is_sign_negative() {
            ""
        } else {
            " "
        };
        write!(
            f,
            "{:>width$}/{}, time ={sign}{:.6e}, dt = {:.6e}",
            self.iteration, self.max_iterations, self.time, self.dt,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Record<I, O> {
    pub info: I,
    pub observables: O,
}

pub struct Monitor<I, O> {
    config: MonitorConfig,
    records: Vec<Record<I, O>>,
}

impl<S: System> Condensate<S> {
    pub fn set_ground_state_monitor(
        &mut self,
        config: MonitorConfig,
    ) -> Result<()> {
        config.validate()?;
        self.ground_state_monitor = Some(Monitor::new(config));

        Ok(())
    }

    pub fn ground_state_monitor(
        &mut self,
    ) -> Option<&mut Monitor<GroundStateInfo, Observables<S>>> {
        self.ground_state_monitor.as_mut()
    }
}

impl<I, O> Monitor<I, O> {
    pub(crate) fn new(config: MonitorConfig) -> Self {
        Self {
            config,
            records: Vec::new(),
        }
    }

    pub fn config(&self) -> &MonitorConfig {
        &self.config
    }

    pub fn records(&self) -> &[Record<I, O>] {
        &self.records
    }

    pub fn take_records(&mut self) -> Vec<Record<I, O>> {
        std::mem::take(&mut self.records)
    }

    pub(crate) fn start_run(&mut self) {
        self.records.clear();
    }

    pub(crate) fn observe(&mut self, iteration: usize, info: I)
    where
        I: fmt::Display,
    {
        if let MonitorInterval::EveryIterations(interval) =
            self.config.print_progress
        {
            if iteration.is_multiple_of(interval) {
                println!("{info}");
            }
        }

        // TODO: Print and record observables.
    }
}
