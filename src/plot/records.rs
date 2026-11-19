use std::path::Path;

use plotters::style::FontStyle;

use super::curve::{CurveAxis, CurvePanel, plot_curve};
use super::helpers::{FixedAxis, plot_error};
use super::style;
use crate::condensate::Condensate;
use crate::error::{Result, SupergrossError};
use crate::monitor::{EvolveInfo, GroundStateInfo, Record};
use crate::observables::Observables;
use crate::system::System;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum AxisScale {
    #[default]
    Linear,
    Log,
}

impl<S: System> Condensate<S> {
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
        return Err(SupergrossError::NoMonitorRecords);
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

    plot_curve(path, [panel], style::CURVE_RECORD_LAYOUT_SCALE)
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
        title_style: FontStyle::Normal,
    })
}
