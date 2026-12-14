use std::f64::consts::{FRAC_PI_2, PI};
use std::path::Path;

use ndarray::ArrayView1;
use num_complex::Complex;
use plotters::coord::Shift;
use plotters::prelude::*;

use super::helpers::{
    FixedAxis, PlotFormat, density_plot_maximum, draw_frame, phase_tick_label,
    plot_error, plot_format, tick_label,
};
use super::{fonts, style};
use crate::error::Result;

pub(super) struct CurveAxis<'a, const N: usize> {
    pub coordinates: FixedAxis<N>,
    pub label: &'a str,
    pub digits: usize,
    pub tick_formatter: Option<fn(&f64, usize) -> String>,
    pub title_style: FontStyle,
}

pub(super) struct CurvePanel<'a, const X: usize, const Y: usize> {
    pub points: Vec<(f64, f64)>,
    pub x: CurveAxis<'a, X>,
    pub y: CurveAxis<'a, Y>,
}

pub(super) type OrderParameterPanel<'a> = CurvePanel<
    'a,
    { style::SPATIAL_TICK_FRACTIONS.len() },
    { style::CURVE_TICK_FRACTIONS.len() },
>;

pub(super) struct CurveLayout {
    pub(super) size: (u32, u32),
    scale: f64,
    label_width: u32,
}

impl<'a> CurveAxis<'a, { style::SPATIAL_TICK_FRACTIONS.len() }> {
    fn spatial(label: &'a str, x: ArrayView1<'_, f64>) -> Self {
        let dx = x[1] - x[0];
        Self {
            coordinates: FixedAxis::spatial(
                x[0] - dx / 2.0,
                x[x.len() - 1] + dx / 2.0,
            ),
            label,
            digits: style::LABEL_SIGNIFICANT_DIGITS
                .max((x.len() as f64).log10().ceil() as usize + 1),
            tick_formatter: None,
            title_style: style::SPATIAL_TITLE_STYLE,
        }
    }
}

pub(super) fn curve_layout_scale(grid_points: usize) -> f64 {
    (grid_points as f64 / style::REFERENCE_PLOT_SIZE).max(1.0)
}

pub(super) fn plot_density_curve<const N: usize>(
    path: &Path,
    axis: (&str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> Result<()> {
    let layout_scale = curve_layout_scale(axis.1.len());
    plot_curve(path, density_panels(axis, components), layout_scale)
}

pub(super) fn plot_phase_curve<const N: usize>(
    path: &Path,
    axis: (&str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> Result<()> {
    let layout_scale = curve_layout_scale(axis.1.len());

    plot_curve(path, phase_panels(axis, components), layout_scale)
}

pub(super) fn plot_density_and_phase_curve<const N: usize>(
    path: &Path,
    axis: (&str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> Result<()> {
    let layout_scale = curve_layout_scale(axis.1.len());
    plot_curve(
        path,
        density_and_phase_panels(axis, components),
        layout_scale,
    )
}

pub(super) fn density_panels<'a, const N: usize>(
    axis: (&'a str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> [[OrderParameterPanel<'a>; N]; 1] {
    [components.map(|psi| CurvePanel::density(axis, psi))]
}

pub(super) fn phase_panels<'a, const N: usize>(
    axis: (&'a str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> [[OrderParameterPanel<'a>; N]; 1] {
    [components.map(|psi| CurvePanel::phase(axis, psi))]
}

pub(super) fn density_and_phase_panels<'a, const N: usize>(
    axis: (&'a str, ArrayView1<'_, f64>),
    components: [ArrayView1<'_, Complex<f64>>; N],
) -> [[OrderParameterPanel<'a>; 2]; N] {
    components.map(|psi| {
        [CurvePanel::density(axis, psi), CurvePanel::phase(axis, psi)]
    })
}

impl<'a>
    CurvePanel<
        'a,
        { style::SPATIAL_TICK_FRACTIONS.len() },
        { style::CURVE_TICK_FRACTIONS.len() },
    >
{
    pub(super) fn density(
        axis: (&'a str, ArrayView1<'_, f64>),
        psi: ArrayView1<'_, Complex<f64>>,
    ) -> Self {
        let (x_label, x) = axis;
        let mut maximum = 0.0_f64;
        let points = x
            .iter()
            .zip(psi)
            .map(|(&x, value)| {
                let density = value.norm_sqr();
                maximum = maximum.max(density);
                (x, density)
            })
            .collect();
        let maximum = density_plot_maximum(maximum);
        Self {
            points,
            x: CurveAxis::spatial(x_label, x),
            y: CurveAxis {
                coordinates: FixedAxis::new(
                    0.0..(style::CURVE_DENSITY_Y_MAX_FACTOR * maximum),
                    style::CURVE_TICK_FRACTIONS
                        .map(|fraction| fraction * maximum),
                ),
                label: "Density",
                digits: style::LABEL_SIGNIFICANT_DIGITS,
                tick_formatter: None,
                title_style: style::DENSITY_TITLE_STYLE,
            },
        }
    }

    pub(super) fn density_axis_maximum(&self) -> f64 {
        self.y.coordinates.range().end
    }

    pub(super) fn phase(
        axis: (&'a str, ArrayView1<'_, f64>),
        psi: ArrayView1<'_, Complex<f64>>,
    ) -> Self {
        let (x_label, x) = axis;
        Self {
            points: x
                .iter()
                .zip(psi)
                .map(|(&x, value)| (x, value.arg()))
                .collect(),
            x: CurveAxis::spatial(x_label, x),
            y: CurveAxis {
                coordinates: FixedAxis::new(
                    (-style::CURVE_PHASE_Y_MAX_FACTOR * PI)
                        ..(style::CURVE_PHASE_Y_MAX_FACTOR * PI),
                    [-PI, -FRAC_PI_2, 0.0, FRAC_PI_2, PI],
                ),
                label: "Phase",
                digits: style::LABEL_SIGNIFICANT_DIGITS,
                tick_formatter: Some(phase_tick_label),
                title_style: style::PHASE_TITLE_STYLE,
            },
        }
    }
}

pub(super) fn plot_curve<
    const ROWS: usize,
    const COLS: usize,
    const X: usize,
    const Y: usize,
>(
    path: &Path,
    panels: [[CurvePanel<'_, X, Y>; COLS]; ROWS],
    layout_scale: f64,
) -> Result<()> {
    let format = plot_format(path)?;
    let labels = panels.iter().flatten().flat_map(|panel| {
        let formatter = panel.y.tick_formatter.unwrap_or(tick_label);
        panel
            .y
            .coordinates
            .key_points(Y)
            .into_iter()
            .map(move |value| formatter(&value, panel.y.digits))
    });
    let layout = curve_layout::<ROWS, COLS>(layout_scale, labels)?;
    match format {
        PlotFormat::Png => {
            let root =
                BitMapBackend::new(path, layout.size).into_drawing_area();
            draw_curve_panels(&root, panels, &layout)?;
            root.present().map_err(plot_error)
        }
        PlotFormat::Svg => {
            let root = SVGBackend::new(path, layout.size).into_drawing_area();
            draw_curve_panels(&root, panels, &layout)?;
            root.present().map_err(plot_error)
        }
    }
}

pub(super) fn curve_layout<const ROWS: usize, const COLS: usize>(
    layout_scale: f64,
    labels: impl IntoIterator<Item = String>,
) -> Result<CurveLayout> {
    fonts::register()?;
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let font =
        (style::FONT_FAMILY, style::TICK_FONT_SIZE * layout_scale).into_font();
    let mut label_width = pixels(style::Y_LABEL_AREA);
    for label in labels {
        let (width, _) = font.box_size(&label).map_err(plot_error)?;
        label_width = label_width.max(width + pixels(style::LABEL_PADDING));
    }
    let size = (
        (pixels(style::REFERENCE_PLOT_SIZE)
            + 1
            + label_width
            + (pixels(style::MARGIN_LEFT) + pixels(style::CURVE_MARGIN_RIGHT)))
            * COLS as u32,
        (pixels(style::CURVE_PLOT_HEIGHT)
            + pixels(style::MARGIN_TOP)
            + pixels(style::X_LABEL_AREA)
            + 1)
            * ROWS as u32,
    );
    Ok(CurveLayout {
        size,
        scale: layout_scale,
        label_width,
    })
}

pub(super) fn draw_curve_panels<
    DB: DrawingBackend,
    const ROWS: usize,
    const COLS: usize,
    const X: usize,
    const Y: usize,
>(
    root: &DrawingArea<DB, Shift>,
    panels: [[CurvePanel<'_, X, Y>; COLS]; ROWS],
    layout: &CurveLayout,
) -> Result<()> {
    root.fill(&style::BACKGROUND_COLOR).map_err(plot_error)?;
    for (area, panel) in root
        .split_evenly((ROWS, COLS))
        .into_iter()
        .zip(panels.into_iter().flatten())
    {
        draw_curve(&area, panel, layout.scale, layout.label_width)?;
    }

    Ok(())
}

fn draw_curve<DB: DrawingBackend, const X: usize, const Y: usize>(
    area: &DrawingArea<DB, Shift>,
    panel: CurvePanel<'_, X, Y>,
    layout_scale: f64,
    label_width: u32,
) -> Result<()> {
    let CurvePanel { points, x, y } = panel;
    let x_tick_formatter = x.tick_formatter.unwrap_or(tick_label);
    let y_tick_formatter = y.tick_formatter.unwrap_or(tick_label);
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
        .x_label_formatter(&|value| x_tick_formatter(value, x.digits))
        .y_label_formatter(&|value| y_tick_formatter(value, y.digits))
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
