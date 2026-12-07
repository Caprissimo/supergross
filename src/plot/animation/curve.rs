use std::io;
use std::path::Path;
use std::time::Duration;

use ndarray::{Array1, ArrayView1};
use num_complex::Complex;

use super::{read_frame, render_frames, snapshots, validate_mp4_path};
use crate::error::Result;
use crate::plot::curve::{
    CurvePanel, curve_layout, curve_layout_scale, density_and_phase_panels,
    density_panels, draw_curve_panels, phase_panels,
};
use crate::plot::helpers::density_maxima;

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
        true,
        |psi, maxima| density_panels::<N>(axis, psi, maxima),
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
        false,
        |psi, _| phase_panels::<N>(axis, psi),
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
        true,
        |psi, maxima| density_and_phase_panels::<N>(axis, psi, maxima),
    )
}

fn animate_curve<
    'a,
    const N: usize,
    const ROWS: usize,
    const COLS: usize,
    const X: usize,
    const Y: usize,
>(
    directory: &Path,
    path: &Path,
    frame_delay: Duration,
    grid_points: usize,
    scan_density: bool,
    panels: impl Fn(
        [ArrayView1<'_, Complex<f64>>; N],
        [f64; N],
    ) -> [[CurvePanel<'a, X, Y>; COLS]; ROWS],
) -> Result<()> {
    validate_mp4_path(path)?;

    let snapshots = snapshots::<N>(directory)?;
    let mut psi = std::array::from_fn(|_| Array1::zeros(grid_points));
    let mut maxima = [0.0_f64; N];
    if scan_density {
        for (_, paths) in &snapshots {
            read_frame(paths, &mut psi)?;
            let frame_maxima = density_maxima(
                &psi.each_ref().map(|component| component.view()),
            );
            for (i, frame_maximum) in frame_maxima.into_iter().enumerate() {
                if !frame_maximum.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("non-finite density in {}", paths[i].display()),
                    )
                    .into());
                }
                maxima[i] = maxima[i].max(frame_maximum);
            }
        }
    }

    let scale = curve_layout_scale(grid_points);
    let layout = curve_layout(
        &panels(psi.each_ref().map(|component| component.view()), maxima),
        scale,
    )?;
    render_frames(
        path,
        layout.size,
        scale,
        frame_delay,
        snapshots,
        |plot, paths| {
            read_frame(paths, &mut psi)?;
            draw_curve_panels(
                plot,
                panels(
                    psi.each_ref().map(|component| component.view()),
                    maxima,
                ),
                &layout,
            )
        },
    )
}
