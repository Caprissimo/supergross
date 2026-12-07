use std::f64::consts::{FRAC_PI_2, PI};
use std::path::Path;

use ndarray::{ArrayView, ArrayView1, Dimension};
use num_complex::Complex;
use plotters::coord::ranged1d::{DefaultFormatting, KeyPointHint};
use plotters::coord::types::RangedCoordf64;
use plotters::prelude::*;

use super::style;
use crate::error::{Result, SuperGrossError};

pub(super) fn plot_error(error: impl std::fmt::Display) -> SuperGrossError {
    SuperGrossError::Plot(error.to_string())
}

pub(super) fn validate_png_path(path: &Path) -> Result<()> {
    if path.extension().and_then(|ext| ext.to_str()) != Some("png") {
        return Err(SuperGrossError::InvalidArgument {
            name: "path",
            reason: "must have a .png extension",
        });
    }

    Ok(())
}

pub(super) fn nearest_grid_index(
    name: &'static str,
    position: f64,
    coordinates: ArrayView1<'_, f64>,
) -> Result<usize> {
    if !position.is_finite() {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be finite",
        });
    }
    let last = coordinates.len() - 1;
    if !(coordinates[0]..=coordinates[last]).contains(&position) {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be within the sampled grid coordinates",
        });
    }
    let spacing = coordinates[1] - coordinates[0];
    let index = ((position - coordinates[0]) / spacing).round() as usize;

    Ok(index.min(last))
}

pub(super) fn density_maximum<D: Dimension>(
    psi: ArrayView<'_, Complex<f64>, D>,
) -> f64 {
    psi.iter().map(Complex::norm_sqr).fold(0.0, f64::max)
}

pub(super) fn density_plot_maximum(maximum: f64) -> f64 {
    if maximum == 0.0 { 1.0 } else { maximum }
}

pub(super) struct FixedAxis<const N: usize> {
    range: RangedCoordf64,
    log_range: Option<RangedCoordf64>,
    ticks: [f64; N],
}

impl<const N: usize> FixedAxis<N> {
    pub(super) fn new(range: std::ops::Range<f64>, ticks: [f64; N]) -> Self {
        Self {
            range: range.into(),
            log_range: None,
            ticks,
        }
    }

    pub(super) fn logarithmic(
        range: std::ops::Range<f64>,
        ticks: [f64; N],
    ) -> Self {
        let log_range = Some((range.start.ln()..range.end.ln()).into());
        Self {
            log_range,
            ..Self::new(range, ticks)
        }
    }
}

impl FixedAxis<5> {
    pub(super) fn spatial(min: f64, max: f64) -> Self {
        let extent = style::SPATIAL_TICK_INSET * min.abs().min(max.abs());
        Self::new(
            min..max,
            style::SPATIAL_TICK_FRACTIONS.map(|fraction| fraction * extent),
        )
    }
}

impl<const N: usize> Ranged for FixedAxis<N> {
    type ValueType = f64;
    type FormatOption = DefaultFormatting;

    fn range(&self) -> std::ops::Range<f64> {
        self.range.range()
    }

    fn map(&self, value: &f64, limit: (i32, i32)) -> i32 {
        match &self.log_range {
            Some(range) => range.map(&value.ln(), limit),
            None => self.range.map(value, limit),
        }
    }

    fn key_points<Hint: KeyPointHint>(&self, _hint: Hint) -> Vec<f64> {
        self.ticks.to_vec()
    }
}

pub(super) fn tick_label(value: &f64, digits: usize) -> String {
    if *value == 0.0 {
        "0.0".into()
    } else if (style::LABEL_FIXED_NOTATION_MIN..style::LABEL_FIXED_NOTATION_MAX)
        .contains(&value.abs())
    {
        let decimals = (digits as f64 - 1.0 - value.abs().log10().floor())
            .max(0.0) as usize;
        format!("{value:.decimals$}")
    } else {
        let decimals = digits - 1;
        format!("{value:.decimals$e}")
    }
}

pub(super) fn phase_tick_label(value: &f64, digits: usize) -> String {
    if *value == -PI {
        "−π".into()
    } else if *value == -FRAC_PI_2 {
        "−π/2".into()
    } else if *value == 0.0 {
        "0".into()
    } else if *value == FRAC_PI_2 {
        "π/2".into()
    } else if *value == PI {
        "π".into()
    } else {
        tick_label(value, digits)
    }
}

pub(super) fn density_tick_label_sample() -> String {
    tick_label(&9.99e-300, style::LABEL_SIGNIFICANT_DIGITS)
}

pub(super) fn phase_tick_label_sample() -> String {
    phase_tick_label(&-FRAC_PI_2, style::LABEL_SIGNIFICANT_DIGITS)
}

pub(super) fn draw_frame<DB: DrawingBackend, CT: CoordTranslate>(
    area: &DrawingArea<DB, CT>,
    style: ShapeStyle,
) -> Result<()> {
    let (width, height) = area.dim_in_pixel();
    area.strip_coord_spec()
        .draw(&Rectangle::new(
            [(0, 0), (width as i32 - 1, height as i32 - 1)],
            style,
        ))
        .map_err(plot_error)
}
