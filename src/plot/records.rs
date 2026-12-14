use std::path::Path;

use plotters::style::FontStyle;

use super::curve::{CurveAxis, CurvePanel, plot_curve};
use super::helpers::{FixedAxis, plot_error};
use super::style;
use crate::condensate::Condensate;
use crate::error::{Result, SuperGrossError};
use crate::monitor::{EvolveInfo, GroundStateInfo, Record};
use crate::observables::Observables;
use crate::system::System;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
/// Scale for an axis in a monitor-record plot.
pub enum AxisScale {
    #[default]
    /// Use a linear axis.
    Linear,
    /// Use a logarithmic axis. Selected values must be positive.
    Log,
}

impl<S: System> Condensate<S> {
    /// Plots the current ground-state monitor records and saves the result as
    /// a PNG or SVG file at `path`.
    ///
    /// Each axis specifies a label, a function selecting a value from a record,
    /// and a scale. This uses records stored through
    /// [`MonitorConfig::record_observables`](crate::MonitorConfig::record_observables)
    /// and does not compute the observables.
    ///
    /// Returns an error if there are no records, if `path` does not have a
    /// `.png` or `.svg` extension, if selected values are non-finite or
    /// invalid for a logarithmic axis, or if plotting fails.
    ///
    /// # Example
    ///
    /// Plot total energy against imaginary time after recording ground-state samples:
    ///
    /// ```no_run
    /// use supergross::AxisScale;
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 10.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.plot_ground_state_records(
    ///     "energy.png",
    ///     ("Imaginary time", |info, _| info.time, AxisScale::Linear),
    ///     ("Total energy", |_, observables| observables.total_energy, AxisScale::Linear),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn plot_ground_state_records(
        &self,
        path: impl AsRef<Path>,
        x: (
            &str,
            impl Fn(&GroundStateInfo, &Observables<S>) -> f64,
            AxisScale,
        ),
        y: (
            &str,
            impl Fn(&GroundStateInfo, &Observables<S>) -> f64,
            AxisScale,
        ),
    ) -> Result<()> {
        plot_records(path.as_ref(), self.ground_state_records(), x, y)
    }

    /// Plots the current evolution monitor records and saves the result as a
    /// PNG or SVG file at `path`.
    ///
    /// Each axis specifies a label, a function selecting a value from a record,
    /// and a scale. This uses records stored through
    /// [`MonitorConfig::record_observables`](crate::MonitorConfig::record_observables)
    /// and does not compute the observables.
    ///
    /// Returns an error if there are no records, if `path` does not have a
    /// `.png` or `.svg` extension, if selected values are non-finite or
    /// invalid for a logarithmic axis, or if plotting fails.
    ///
    /// # Example
    ///
    /// Plot total energy against real time after recording evolve samples:
    ///
    /// ```no_run
    /// use supergross::AxisScale;
    /// # use supergross::{Condensate1D1C, CondensateConfig1D1C};
    /// # fn main() -> Result<(), supergross::SuperGrossError> {
    /// # let condensate = Condensate1D1C::new(CondensateConfig1D1C {
    /// #     grid_points_log2: 6,
    /// #     length: 10.0,
    /// #     normalization: 1.0,
    /// #     mass: 1.0,
    /// # })?;
    /// condensate.plot_evolve_records(
    ///     "energy.png",
    ///     ("Real time", |info, _| info.time, AxisScale::Linear),
    ///     ("Total energy", |_, observables| observables.total_energy, AxisScale::Linear),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn plot_evolve_records(
        &self,
        path: impl AsRef<Path>,
        x: (
            &str,
            impl Fn(&EvolveInfo, &Observables<S>) -> f64,
            AxisScale,
        ),
        y: (
            &str,
            impl Fn(&EvolveInfo, &Observables<S>) -> f64,
            AxisScale,
        ),
    ) -> Result<()> {
        plot_records(path.as_ref(), self.evolve_records(), x, y)
    }
}

fn plot_records<I, O>(
    path: &Path,
    records: &[Record<I, O>],
    x: (&str, impl Fn(&I, &O) -> f64, AxisScale),
    y: (&str, impl Fn(&I, &O) -> f64, AxisScale),
) -> Result<()> {
    if records.is_empty() {
        return Err(SuperGrossError::NoMonitorRecords);
    }
    let points: Vec<_> = records
        .iter()
        .map(|record| {
            (
                x.1(&record.info, &record.observables),
                y.1(&record.info, &record.observables),
            )
        })
        .collect();
    let panel = CurvePanel {
        x: record_axis(x.0, points.iter().map(|point| point.0), x.2)?,
        y: record_axis(y.0, points.iter().map(|point| point.1), y.2)?,
        points,
    };

    plot_curve(path, [[panel]], style::CURVE_RECORD_LAYOUT_SCALE)
}

fn record_axis(
    label: &str,
    values: impl Iterator<Item = f64>,
    scale: AxisScale,
) -> Result<CurveAxis<'_, { style::CURVE_TICK_FRACTIONS.len() }>> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in values {
        if !value.is_finite() {
            return Err(plot_error("record quantities must be finite"));
        }
        if scale == AxisScale::Log && value <= 0.0 {
            return Err(plot_error(
                "logarithmic record quantities must be positive",
            ));
        }
        let value = match scale {
            AxisScale::Linear => value,
            AxisScale::Log => value.ln(),
        };
        min = min.min(value);
        max = max.max(value);
    }
    let padding = if min == max {
        style::CURVE_RECORD_AXIS_PADDING_FRACTION
            * min.abs().max(style::CURVE_RECORD_CONSTANT_AXIS_MIN_SCALE)
    } else {
        style::CURVE_RECORD_AXIS_PADDING_FRACTION * (max - min)
    };
    let start = min - padding;
    let end = max + padding;
    let ticks = style::CURVE_TICK_FRACTIONS
        .map(|fraction| min + (max - min) * fraction);
    let coordinates = match scale {
        AxisScale::Linear => FixedAxis::new(start..end, ticks),
        AxisScale::Log => {
            let start = start.exp();
            let end = end.exp();
            if start <= 0.0 || !end.is_finite() {
                return Err(plot_error(
                    "logarithmic record axis range is too large",
                ));
            }
            FixedAxis::logarithmic(start..end, ticks.map(f64::exp))
        }
    };

    Ok(CurveAxis {
        coordinates,
        label,
        digits: style::LABEL_SIGNIFICANT_DIGITS,
        tick_formatter: None,
        title_style: FontStyle::Normal,
    })
}
