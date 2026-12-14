use std::f64::consts::PI;
use std::ops::Range;
use std::path::Path;

use ndarray::{ArrayView1, ArrayView2};
use num_complex::Complex;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::colors::colormaps::{ColorMap, DerivedColorMap};

use super::helpers::{
    FixedAxis, PlotFormat, density_maximum, density_plot_maximum, draw_frame,
    phase_tick_label, plot_error, plot_format, tick_label,
};
use super::{fonts, style};
use crate::error::Result;

pub(super) struct HeatmapPanel<'a> {
    pub psi: ArrayView2<'a, Complex<f64>>,
    pub value: fn(&Complex<f64>) -> f64,
    pub range: Range<f64>,
    pub tick_fractions: &'a [f64],
    pub tick_formatter: Option<fn(&f64, usize) -> String>,
    pub label: &'a str,
    pub title_style: FontStyle,
    pub colors: &'a [RGBColor],
}

pub(super) struct HeatmapLayout {
    pub(super) size: (u32, u32),
    pub(super) scale: f64,
    y_label_width: u32,
    colorbar_label_width: u32,
}

impl<'a> HeatmapPanel<'a> {
    fn density(psi: ArrayView2<'a, Complex<f64>>) -> Self {
        Self {
            psi,
            value: Complex::norm_sqr,
            range: 0.0..density_plot_maximum(density_maximum(psi)),
            tick_fractions: &style::HEATMAP_COLORBAR_TICK_FRACTIONS,
            tick_formatter: None,
            label: "Density",
            title_style: style::DENSITY_TITLE_STYLE,
            colors: style::HEATMAP_COLORS,
        }
    }

    pub(super) fn phase(psi: ArrayView2<'a, Complex<f64>>) -> Self {
        Self {
            psi,
            value: |value| value.arg(),
            range: -PI..PI,
            tick_fractions: &style::HEATMAP_PHASE_COLORBAR_TICK_FRACTIONS,
            tick_formatter: Some(phase_tick_label),
            label: "Phase",
            title_style: style::PHASE_TITLE_STYLE,
            colors: style::HEATMAP_PHASE_COLORS,
        }
    }

    fn tick_label(&self, fraction: f64) -> String {
        let tick_formatter = self.tick_formatter.unwrap_or(tick_label);
        tick_formatter(
            &(self.range.start
                + fraction * (self.range.end - self.range.start)),
            style::LABEL_SIGNIFICANT_DIGITS,
        )
    }
}

pub(super) fn plot_heatmap<const N: usize>(
    path: &Path,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> Result<()> {
    plot_heatmap_panels(path, axes, density_panels(components))
}

pub(super) fn plot_phase_heatmap<const N: usize>(
    path: &Path,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> Result<()> {
    plot_heatmap_panels(path, axes, phase_panels(components))
}

pub(super) fn plot_density_and_phase_heatmap<const N: usize>(
    path: &Path,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> Result<()> {
    plot_heatmap_panels(path, axes, density_and_phase_panels(components))
}

pub(super) fn density_panels<const N: usize>(
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> [[HeatmapPanel<'_>; N]; 1] {
    [components.map(HeatmapPanel::density)]
}

pub(super) fn phase_panels<const N: usize>(
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> [[HeatmapPanel<'_>; N]; 1] {
    [components.map(HeatmapPanel::phase)]
}

pub(super) fn density_and_phase_panels<const N: usize>(
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> [[HeatmapPanel<'_>; 2]; N] {
    components.map(|psi| [HeatmapPanel::density(psi), HeatmapPanel::phase(psi)])
}

pub(super) fn plot_heatmap_panels<const ROWS: usize, const COLS: usize>(
    path: &Path,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    panels: [[HeatmapPanel<'_>; COLS]; ROWS],
) -> Result<()> {
    let format = plot_format(path)?;
    let labels = panels.iter().flatten().flat_map(|panel| {
        panel
            .tick_fractions
            .iter()
            .map(|&fraction| panel.tick_label(fraction))
    });
    let layout = heatmap_layout::<ROWS, COLS>(axes, labels)?;
    match format {
        PlotFormat::Png => {
            let root =
                BitMapBackend::new(path, layout.size).into_drawing_area();
            draw_heatmap_panels(&root, axes, panels, &layout)?;
            root.present().map_err(plot_error)
        }
        PlotFormat::Svg => {
            let root = SVGBackend::new(path, layout.size).into_drawing_area();
            draw_heatmap_panels(&root, axes, panels, &layout)?;
            root.present().map_err(plot_error)
        }
    }
}

pub(super) fn heatmap_layout<const ROWS: usize, const COLS: usize>(
    axes: [(&str, ArrayView1<'_, f64>); 2],
    labels: impl IntoIterator<Item = String>,
) -> Result<HeatmapLayout> {
    fonts::register()?;
    let [(_, x), (_, y)] = axes;
    let dx = x[1] - x[0];
    let dy = y[1] - y[0];
    let xmin = x[0] - dx / 2.0;
    let xmax = x[x.len() - 1] + dx / 2.0;
    let ymin = y[0] - dy / 2.0;
    let ymax = y[y.len() - 1] + dy / 2.0;
    let lx = xmax - xmin;
    let ly = ymax - ymin;
    let scale = (style::REFERENCE_PLOT_SIZE / lx.max(ly))
        .max(1.0 / dx)
        .max(1.0 / dy);
    let width = (lx * scale).ceil() as u32 + 1;
    let height = (ly * scale).ceil() as u32 + 1;
    let layout_scale =
        (width.max(height) - 1) as f64 / style::REFERENCE_PLOT_SIZE;
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let label_size = style::TICK_FONT_SIZE * layout_scale;
    let font = (style::FONT_FAMILY, label_size).into_font();
    let mut colorbar_label_width = pixels(style::HEATMAP_COLORBAR_LABEL_AREA);
    for label in labels {
        let (width, _) = font.box_size(&label).map_err(plot_error)?;
        colorbar_label_width =
            colorbar_label_width.max(width + pixels(style::LABEL_PADDING));
    }
    let y_digits = style::LABEL_SIGNIFICANT_DIGITS
        .max((y.len() as f64).log10().ceil() as usize + 1);
    let mut y_label_width = pixels(style::Y_LABEL_AREA);
    for value in FixedAxis::spatial(ymin, ymax)
        .key_points(style::SPATIAL_TICK_FRACTIONS.len())
    {
        let (width, _) = font
            .box_size(&tick_label(&value, y_digits))
            .map_err(plot_error)?;
        y_label_width = y_label_width.max(width + pixels(style::LABEL_PADDING));
    }
    let map_padding = pixels(style::MARGIN_LEFT) + y_label_width;
    let size = (
        width
            + map_padding
            + (pixels(style::HEATMAP_COLORBAR_WIDTH)
                + pixels(style::HEATMAP_COLORBAR_MARGIN_LEFT)
                + pixels(style::HEATMAP_COLORBAR_MARGIN_RIGHT))
            + colorbar_label_width,
        height + pixels(style::MARGIN_TOP) + pixels(style::X_LABEL_AREA),
    );
    Ok(HeatmapLayout {
        size: (size.0 * COLS as u32, size.1 * ROWS as u32),
        scale: layout_scale,
        y_label_width,
        colorbar_label_width,
    })
}

pub(super) fn draw_heatmap_panels<
    DB: DrawingBackend,
    const ROWS: usize,
    const COLS: usize,
>(
    root: &DrawingArea<DB, Shift>,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    panels: [[HeatmapPanel<'_>; COLS]; ROWS],
    layout: &HeatmapLayout,
) -> Result<()> {
    root.fill(&style::BACKGROUND_COLOR).map_err(plot_error)?;
    for (area, panel) in root
        .split_evenly((ROWS, COLS))
        .into_iter()
        .zip(panels.into_iter().flatten())
    {
        draw_heatmap(
            &area,
            axes,
            panel,
            layout.scale,
            layout.y_label_width,
            layout.colorbar_label_width,
        )?;
    }

    Ok(())
}

fn draw_heatmap<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    panel: HeatmapPanel<'_>,
    layout_scale: f64,
    y_label_width: u32,
    colorbar_label_width: u32,
) -> Result<()> {
    let [(x_label, x), (y_label, y)] = axes;
    let dx = x[1] - x[0];
    let dy = y[1] - y[0];
    let xmin = x[0] - dx / 2.0;
    let xmax = x[x.len() - 1] + dx / 2.0;
    let ymin = y[0] - dy / 2.0;
    let ymax = y[y.len() - 1] + dy / 2.0;
    let pixels = |size: f64| (size * layout_scale).round() as u32;
    let label_size = style::TICK_FONT_SIZE * layout_scale;
    let title_size = style::TITLE_FONT_SIZE * layout_scale;
    let axis_style = style::AXIS_COLOR.stroke_width(pixels(style::AXIS_WIDTH));
    let x_digits = style::LABEL_SIGNIFICANT_DIGITS
        .max((x.len() as f64).log10().ceil() as usize + 1);
    let y_digits = style::LABEL_SIGNIFICANT_DIGITS
        .max((y.len() as f64).log10().ceil() as usize + 1);
    let colormap = DerivedColorMap::new(panel.colors);
    let (width, _) = area.dim_in_pixel();
    let (map, bar) = area.split_horizontally(
        width
            - (pixels(style::HEATMAP_COLORBAR_WIDTH)
                + pixels(style::HEATMAP_COLORBAR_MARGIN_LEFT)
                + pixels(style::HEATMAP_COLORBAR_MARGIN_RIGHT))
            - colorbar_label_width,
    );

    let mut chart = ChartBuilder::on(&map)
        .margin_left(pixels(style::MARGIN_LEFT))
        .margin_top(pixels(style::MARGIN_TOP))
        .x_label_area_size(pixels(style::X_LABEL_AREA))
        .y_label_area_size(y_label_width)
        .build_cartesian_2d(
            FixedAxis::spatial(xmin, xmax),
            FixedAxis::spatial(ymin, ymax),
        )
        .map_err(plot_error)?;

    chart
        .draw_series(panel.psi.indexed_iter().map(|((i, j), value)| {
            let x = x[i];
            let y = y[j];
            Rectangle::new(
                [(x - dx / 2.0, y - dy / 2.0), (x + dx / 2.0, y + dy / 2.0)],
                colormap
                    .get_color(
                        ((panel.value)(value) - panel.range.start)
                            / (panel.range.end - panel.range.start),
                    )
                    .filled(),
            )
        }))
        .map_err(plot_error)?;
    chart
        .configure_mesh()
        .disable_mesh()
        .axis_style(axis_style)
        .label_style((style::FONT_FAMILY, label_size))
        .axis_desc_style((
            style::FONT_FAMILY,
            title_size,
            style::SPATIAL_TITLE_STYLE,
        ))
        .x_label_formatter(&|value| tick_label(value, x_digits))
        .y_label_formatter(&|value| tick_label(value, y_digits))
        .set_tick_mark_size(
            LabelAreaPosition::Bottom,
            pixels(style::TICK_LENGTH),
        )
        .set_tick_mark_size(LabelAreaPosition::Left, pixels(style::TICK_LENGTH))
        .x_desc(x_label)
        .y_desc(y_label)
        .draw()
        .map_err(plot_error)?;

    let samples = style::HEATMAP_COLORBAR_SAMPLES;
    let mut colorbar = ChartBuilder::on(&bar)
        .margin_left(pixels(style::HEATMAP_COLORBAR_MARGIN_LEFT))
        .margin_right(pixels(style::HEATMAP_COLORBAR_MARGIN_RIGHT))
        .margin_top(pixels(style::MARGIN_TOP))
        .x_label_area_size(pixels(style::X_LABEL_AREA))
        .right_y_label_area_size(colorbar_label_width)
        .build_cartesian_2d(
            0.0..1.0,
            FixedAxis::new(0.0..samples as f64, []).with_key_points(
                panel
                    .tick_fractions
                    .iter()
                    .map(|fraction| fraction * samples as f64)
                    .collect(),
            ),
        )
        .map_err(plot_error)?;
    colorbar
        .draw_series((0..samples).map(|i| {
            Rectangle::new(
                [(0.0, i as f64), (1.0, (i + 1) as f64)],
                colormap
                    .get_color((i as f64 + 0.5) / samples as f64)
                    .filled(),
            )
        }))
        .map_err(plot_error)?;
    colorbar
        .configure_mesh()
        .disable_mesh()
        .axis_style(axis_style)
        .disable_x_axis()
        .label_style((style::FONT_FAMILY, label_size))
        .axis_desc_style((style::FONT_FAMILY, title_size, panel.title_style))
        .y_desc(panel.label)
        .y_label_formatter(&|value| panel.tick_label(*value / samples as f64))
        .set_tick_mark_size(
            LabelAreaPosition::Right,
            pixels(style::TICK_LENGTH),
        )
        .draw()
        .map_err(plot_error)?;

    draw_frame(chart.plotting_area(), axis_style)?;
    draw_frame(colorbar.plotting_area(), axis_style)
}
