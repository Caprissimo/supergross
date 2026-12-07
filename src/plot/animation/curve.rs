use std::path::{Path, PathBuf};
use std::time::Duration;

use ndarray::{ArrayView1, Ix1};
use num_complex::Complex;

use super::{render_frames, validate_densities};
use crate::error::Result;
use crate::plot::curve::{
    OrderParameterPanel, curve_layout, curve_layout_scale,
    density_and_phase_panels, density_panels, draw_curve_panels, phase_panels,
};
use crate::plot::helpers::{
    density_tick_label_sample, phase_tick_label_sample,
};

pub(in crate::plot) fn animate_density_curve<const N: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axis: (&str, ArrayView1<'_, f64>),
) -> Result<()> {
    animate_curve(
        directory,
        path,
        frame_delay,
        axis.1.len(),
        [density_tick_label_sample()],
        |psi, paths| {
            let panels = density_panels::<N>(axis, psi);
            validate_densities(
                paths,
                panels[0]
                    .each_ref()
                    .map(|panel| panel.density_axis_maximum()),
            )?;
            Ok(panels)
        },
    )
}

pub(in crate::plot) fn animate_phase_curve<const N: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axis: (&str, ArrayView1<'_, f64>),
) -> Result<()> {
    animate_curve(
        directory,
        path,
        frame_delay,
        axis.1.len(),
        [phase_tick_label_sample()],
        |psi, _| Ok(phase_panels::<N>(axis, psi)),
    )
}

pub(in crate::plot) fn animate_density_and_phase_curve<const N: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    axis: (&str, ArrayView1<'_, f64>),
) -> Result<()> {
    animate_curve(
        directory,
        path,
        frame_delay,
        axis.1.len(),
        [density_tick_label_sample(), phase_tick_label_sample()],
        |psi, paths| {
            let panels = density_and_phase_panels::<N>(axis, psi);
            validate_densities(
                paths,
                panels.each_ref().map(|row| row[0].density_axis_maximum()),
            )?;
            Ok(panels)
        },
    )
}

fn animate_curve<'a, const N: usize, const ROWS: usize, const COLS: usize>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    grid_points: usize,
    labels: impl IntoIterator<Item = String>,
    panels: impl Fn(
        [ArrayView1<'_, Complex<f64>>; N],
        &[PathBuf; N],
    ) -> Result<[[OrderParameterPanel<'a>; COLS]; ROWS]>,
) -> Result<()> {
    let scale = curve_layout_scale(grid_points);
    let layout = curve_layout::<ROWS, COLS>(scale, labels)?;
    render_frames(
        directory,
        path,
        layout.size,
        scale,
        frame_delay,
        Ix1(grid_points),
        |plot, psi, paths| {
            draw_curve_panels(plot, panels(psi, paths)?, &layout)
        },
    )
}
