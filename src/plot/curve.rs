use std::path::Path;

use ndarray::ArrayView1;
use num_complex::Complex;
use plotters::coord::Shift;
use plotters::prelude::*;

use super::helpers::{
    FixedAxis, density_maxima, draw_frame, plot_error, tick_label,
    validate_png_path,
};
use super::{fonts, style};
use crate::error::Result;

pub(super) fn plot_curve<const N: usize>(
    path: &Path,
    axis: (&str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> Result<()> {
    validate_png_path(path)?;
    fonts::register()?;
    let maxima = density_maxima(&components)?;
    let layout_scale =
        (axis.1.len() as f64 / style::REFERENCE_PLOT_SIZE).max(1.0);
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let font =
        (style::FONT_FAMILY, style::TICK_FONT_SIZE * layout_scale).into_font();
    let mut label_width = pixels(style::Y_LABEL_AREA);
    for maximum in maxima {
        for value in style::DENSITY_TICKS.map(|fraction| fraction * maximum) {
            let (width, _) = font
                .box_size(&tick_label(&value, style::LABEL_DIGITS))
                .map_err(plot_error)?;
            label_width = label_width.max(width + pixels(style::LABEL_PADDING));
        }
    }
    let size = (
        (pixels(style::REFERENCE_PLOT_SIZE)
            + 1
            + label_width
            + (pixels(style::MARGIN_LEFT) + pixels(style::CURVE_MARGIN_RIGHT)))
            * N as u32,
        (pixels(style::CURVE_PLOT_HEIGHT)
            + pixels(style::MARGIN_TOP)
            + pixels(style::X_LABEL_AREA))
            + 1,
    );
    let root = BitMapBackend::new(path, size).into_drawing_area();
    root.fill(&style::BACKGROUND_COLOR).map_err(plot_error)?;
    for ((area, psi), maximum) in root
        .split_evenly((1, N))
        .into_iter()
        .zip(components)
        .zip(maxima)
    {
        draw_curve(&area, axis, psi, maximum, layout_scale, label_width)?;
    }

    root.present().map_err(plot_error)
}

fn draw_curve<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    axis: (&str, ArrayView1<'_, f64>),
    psi: ArrayView1<'_, Complex<f64>>,
    maximum: f64,
    layout_scale: f64,
    label_width: u32,
) -> Result<()> {
    let (x_label, x) = axis;
    let dx = x[1] - x[0];
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let axis_style = style::AXIS_COLOR.stroke_width(pixels(style::AXIS_WIDTH));
    let x_digits =
        style::LABEL_DIGITS.max((x.len() as f64).log10().ceil() as usize + 1);

    let mut chart = ChartBuilder::on(area)
        .margin_left(pixels(style::MARGIN_LEFT))
        .margin_right(pixels(style::CURVE_MARGIN_RIGHT))
        .margin_top(pixels(style::MARGIN_TOP))
        .x_label_area_size(pixels(style::X_LABEL_AREA))
        .y_label_area_size(label_width)
        .build_cartesian_2d(
            FixedAxis::spatial(x[0] - dx / 2.0, x[x.len() - 1] + dx / 2.0),
            FixedAxis::new(
                0.0..(style::CURVE_Y_MAX_FACTOR * maximum),
                style::DENSITY_TICKS.map(|fraction| fraction * maximum),
            ),
        )
        .map_err(plot_error)?;

    chart
        .draw_series(std::iter::once(PathElement::new(
            x.iter()
                .zip(psi)
                .map(|(&x, value)| (x, value.norm_sqr()))
                .collect::<Vec<_>>(),
            style::CURVE_COLOR.stroke_width(pixels(style::CURVE_WIDTH)),
        )))
        .map_err(plot_error)?;
    chart
        .configure_mesh()
        .disable_mesh()
        .axis_style(axis_style)
        .label_style((style::FONT_FAMILY, style::TICK_FONT_SIZE * layout_scale))
        .axis_desc_style((
            style::FONT_FAMILY,
            style::TITLE_FONT_SIZE * layout_scale,
            style::DENSITY_TITLE_STYLE,
        ))
        .x_label_formatter(&|value| tick_label(value, x_digits))
        .y_label_formatter(&|value| tick_label(value, style::LABEL_DIGITS))
        .set_tick_mark_size(
            LabelAreaPosition::Bottom,
            pixels(style::TICK_LENGTH),
        )
        .set_tick_mark_size(LabelAreaPosition::Left, pixels(style::TICK_LENGTH))
        .y_desc("Density")
        .draw()
        .map_err(plot_error)?;
    chart
        .configure_mesh()
        .disable_mesh()
        .disable_x_axis()
        .disable_y_axis()
        .axis_desc_style((
            style::FONT_FAMILY,
            style::TITLE_FONT_SIZE * layout_scale,
            style::SPATIAL_TITLE_STYLE,
        ))
        .x_desc(x_label)
        .draw()
        .map_err(plot_error)?;

    draw_frame(chart.plotting_area(), axis_style)
}
