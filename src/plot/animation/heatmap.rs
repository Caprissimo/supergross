use std::path::{Path, PathBuf};
use std::time::Duration;

use ndarray::{ArrayView1, ArrayView2, Axis, Ix2, Ix3};
use num_complex::Complex;

use super::{render_frames, validate_densities};
use crate::error::Result;
use crate::plot::heatmap::{
    HeatmapPanel, density_and_phase_panels, density_panels,
    draw_heatmap_panels, heatmap_layout, phase_panels,
};
use crate::plot::helpers::{
    density_tick_label_sample, phase_tick_label_sample,
};

pub(in crate::plot) fn animate_density_heatmap<const N: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    volume: Option<(Ix3, Axis, usize)>,
) -> Result<()> {
    animate_heatmap(
        directory,
        path,
        frame_delay,
        axes,
        volume,
        [density_tick_label_sample()],
        checked_density_panels::<N>,
    )
}

fn checked_density_panels<'a, const N: usize>(
    psi: [ArrayView2<'a, Complex<f64>>; N],
    paths: &[PathBuf; N],
) -> Result<[[HeatmapPanel<'a>; N]; 1]> {
    let panels = density_panels::<N>(psi);
    validate_densities(
        paths,
        panels[0].each_ref().map(|panel| panel.range.end),
    )?;

    Ok(panels)
}

pub(in crate::plot) fn animate_phase_heatmap<const N: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    volume: Option<(Ix3, Axis, usize)>,
) -> Result<()> {
    animate_heatmap(
        directory,
        path,
        frame_delay,
        axes,
        volume,
        [phase_tick_label_sample()],
        |psi, _| Ok(phase_panels::<N>(psi)),
    )
}

pub(in crate::plot) fn animate_density_and_phase_heatmap<const N: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    volume: Option<(Ix3, Axis, usize)>,
) -> Result<()> {
    animate_heatmap(
        directory,
        path,
        frame_delay,
        axes,
        volume,
        [density_tick_label_sample(), phase_tick_label_sample()],
        |psi, paths| {
            let panels = density_and_phase_panels::<N>(psi);
            validate_densities(
                paths,
                panels.each_ref().map(|row| row[0].range.end),
            )?;
            Ok(panels)
        },
    )
}

fn animate_heatmap<const N: usize, const ROWS: usize, const COLS: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axes: [(&str, ArrayView1<'_, f64>); 2],
    volume: Option<(Ix3, Axis, usize)>,
    labels: impl IntoIterator<Item = String>,
    panels: impl for<'a> Fn(
        [ArrayView2<'a, Complex<f64>>; N],
        &[PathBuf; N],
    ) -> Result<[[HeatmapPanel<'a>; COLS]; ROWS]>,
) -> Result<()> {
    let layout = heatmap_layout::<ROWS, COLS>(axes, labels)?;

    match volume {
        Some((shape, axis, index)) => render_frames(
            directory,
            path,
            layout.size,
            layout.scale,
            frame_delay,
            shape,
            |plot, psi, paths| {
                let plane = psi.map(|psi| psi.index_axis_move(axis, index));
                draw_heatmap_panels(plot, axes, panels(plane, paths)?, &layout)
            },
        ),
        None => render_frames(
            directory,
            path,
            layout.size,
            layout.scale,
            frame_delay,
            Ix2(axes[0].1.len(), axes[1].1.len()),
            |plot, psi, paths| {
                draw_heatmap_panels(plot, axes, panels(psi, paths)?, &layout)
            },
        ),
    }
}
