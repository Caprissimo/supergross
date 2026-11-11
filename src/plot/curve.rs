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

pub(super) struct CurveAxis<'a, const N: usize> {
    pub coordinates: FixedAxis<N>,
    pub label: &'a str,
    pub digits: usize,
    pub title_style: FontStyle,
}

pub(super) struct CurvePanel<'a, const X: usize, const Y: usize> {
    pub points: Vec<(f64, f64)>,
    pub x: CurveAxis<'a, X>,
    pub y: CurveAxis<'a, Y>,
}

pub(super) fn plot_density_curve<const N: usize>(
    path: &Path,
    axis: (&str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> Result<()> {
    let maxima = density_maxima(&components)?;
    let layout_scale =
        (axis.1.len() as f64 / style::REFERENCE_PLOT_SIZE).max(1.0);
    let (x_label, x) = axis;
    let dx = x[1] - x[0];
    let panels = std::array::from_fn(|i| CurvePanel {
        points: x
            .iter()
            .zip(components[i])
            .map(|(&x, value)| (x, value.norm_sqr()))
            .collect(),
        x: CurveAxis {
            coordinates: FixedAxis::spatial(
                x[0] - dx / 2.0,
                x[x.len() - 1] + dx / 2.0,
            ),
            label: x_label,
            digits: style::LABEL_SIGNIFICANT_DIGITS
                .max((x.len() as f64).log10().ceil() as usize + 1),
            title_style: style::SPATIAL_TITLE_STYLE,
        },
        y: CurveAxis {
            coordinates: FixedAxis::new(
                0.0..(style::CURVE_DENSITY_Y_MAX_FACTOR * maxima[i]),
                style::CURVE_TICK_FRACTIONS
                    .map(|fraction| fraction * maxima[i]),
            ),
            label: "Density",
            digits: style::LABEL_SIGNIFICANT_DIGITS,
            title_style: style::DENSITY_TITLE_STYLE,
        },
    });

    plot_curve::<
        N,
        { style::SPATIAL_TICK_FRACTIONS.len() },
        { style::CURVE_TICK_FRACTIONS.len() },
    >(path, panels, layout_scale)
}

pub(super) fn plot_curve<const N: usize, const X: usize, const Y: usize>(
    path: &Path,
    panels: [CurvePanel<'_, X, Y>; N],
    layout_scale: f64,
) -> Result<()> {
    validate_png_path(path)?;
    fonts::register()?;
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let font =
        (style::FONT_FAMILY, style::TICK_FONT_SIZE * layout_scale).into_font();
    let mut label_width = pixels(style::Y_LABEL_AREA);
    for panel in &panels {
        for value in panel.y.coordinates.key_points(Y) {
            let (width, _) = font
                .box_size(&tick_label(&value, panel.y.digits))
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
    for (area, panel) in root.split_evenly((1, N)).into_iter().zip(panels) {
        draw_curve(&area, panel, layout_scale, label_width)?;
    }

    root.present().map_err(plot_error)
}

fn draw_curve<DB: DrawingBackend, const X: usize, const Y: usize>(
    area: &DrawingArea<DB, Shift>,
    panel: CurvePanel<'_, X, Y>,
    layout_scale: f64,
    label_width: u32,
) -> Result<()> {
    let CurvePanel { points, x, y } = panel;
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let axis_style = style::AXIS_COLOR.stroke_width(pixels(style::AXIS_WIDTH));

    let mut chart = ChartBuilder::on(area)
        .margin_left(pixels(style::MARGIN_LEFT))
        .margin_right(pixels(style::CURVE_MARGIN_RIGHT))
        .margin_top(pixels(style::MARGIN_TOP))
        .x_label_area_size(pixels(style::X_LABEL_AREA))
        .y_label_area_size(label_width)
        .build_cartesian_2d(x.coordinates, y.coordinates)
        .map_err(plot_error)?;

    chart
        .draw_series(std::iter::once(PathElement::new(
            points,
            style::CURVE_LINE_COLOR
                .stroke_width(pixels(style::CURVE_LINE_WIDTH)),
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
            y.title_style,
        ))
        .x_label_formatter(&|value| tick_label(value, x.digits))
        .y_label_formatter(&|value| tick_label(value, y.digits))
        .set_tick_mark_size(
            LabelAreaPosition::Bottom,
            pixels(style::TICK_LENGTH),
        )
        .set_tick_mark_size(LabelAreaPosition::Left, pixels(style::TICK_LENGTH))
        .y_desc(y.label)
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
            x.title_style,
        ))
        .x_desc(x.label)
        .draw()
        .map_err(plot_error)?;

    draw_frame(chart.plotting_area(), axis_style)
}
