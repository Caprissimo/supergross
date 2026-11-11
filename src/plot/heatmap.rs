use std::path::Path;

use ndarray::{ArrayView1, ArrayView2};
use num_complex::Complex;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::colors::colormaps::{ColorMap, DerivedColorMap};

use super::helpers::{
    FixedAxis, density_maxima, draw_frame, plot_error, tick_label,
    validate_png_path,
};
use super::{fonts, style};
use crate::error::Result;

pub(super) fn plot_heatmap<const N: usize>(
    path: &Path,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    components: [ArrayView2<'_, Complex<f64>>; N],
) -> Result<()> {
    validate_png_path(path)?;
    fonts::register()?;
    let maxima = density_maxima(&components)?;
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
    for maximum in maxima {
        for value in style::HEATMAP_COLORBAR_TICK_FRACTIONS
            .map(|fraction| fraction * maximum)
        {
            let (width, _) = font
                .box_size(&tick_label(&value, style::LABEL_SIGNIFICANT_DIGITS))
                .map_err(plot_error)?;
            colorbar_label_width =
                colorbar_label_width.max(width + pixels(style::LABEL_PADDING));
        }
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
    let root = BitMapBackend::new(path, (size.0 * N as u32, size.1))
        .into_drawing_area();
    root.fill(&style::BACKGROUND_COLOR).map_err(plot_error)?;
    for ((area, psi), maximum) in root
        .split_evenly((1, N))
        .into_iter()
        .zip(components)
        .zip(maxima)
    {
        draw_heatmap(
            &area,
            axes,
            psi,
            maximum,
            layout_scale,
            y_label_width,
            colorbar_label_width,
        )?;
    }

    root.present().map_err(plot_error)
}

fn draw_heatmap<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    psi: ArrayView2<'_, Complex<f64>>,
    maximum: f64,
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
    let colormap = DerivedColorMap::new(style::HEATMAP_COLORS);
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
        .draw_series(psi.indexed_iter().map(|((i, j), value)| {
            let x = x[i];
            let y = y[j];
            Rectangle::new(
                [(x - dx / 2.0, y - dy / 2.0), (x + dx / 2.0, y + dy / 2.0)],
                colormap.get_color(value.norm_sqr() / maximum).filled(),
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
            (0..samples).with_key_points(
                style::HEATMAP_COLORBAR_TICK_FRACTIONS
                    .map(|fraction| (fraction * samples as f64).round() as i32)
                    .to_vec(),
            ),
        )
        .map_err(plot_error)?;
    colorbar
        .draw_series((0..samples).map(|i| {
            Rectangle::new(
                [(0.0, i), (1.0, i + 1)],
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
        .axis_desc_style((
            style::FONT_FAMILY,
            title_size,
            style::DENSITY_TITLE_STYLE,
        ))
        .y_desc("Density")
        .y_label_formatter(&|value| {
            tick_label(
                &(*value as f64 / samples as f64 * maximum),
                style::LABEL_SIGNIFICANT_DIGITS,
            )
        })
        .set_tick_mark_size(
            LabelAreaPosition::Right,
            pixels(style::TICK_LENGTH),
        )
        .draw()
        .map_err(plot_error)?;

    draw_frame(chart.plotting_area(), axis_style)?;
    draw_frame(colorbar.plotting_area(), axis_style)
}
