mod curve;
mod heatmap;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use ndarray::{Array, ArrayView, ArrayViewMut, Dimension};
use num_complex::Complex;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use super::helpers::plot_error;
use super::style;
use crate::error::{Result, SuperGrossError};
use crate::io::read_bin;

pub(super) use curve::{
    animate_density_and_phase_curve, animate_density_curve, animate_phase_curve,
};
pub(super) use heatmap::{
    animate_density_and_phase_heatmap, animate_density_heatmap,
    animate_phase_heatmap,
};

fn validate_mp4_path(path: &Path) -> Result<()> {
    if path.extension().and_then(|ext| ext.to_str()) != Some("mp4") {
        return Err(SuperGrossError::InvalidArgument {
            name: "path",
            reason: "must have an .mp4 extension",
        });
    }

    Ok(())
}

fn render_frames<D: Dimension, const N: usize>(
    directory: &Path,
    path: &Path,
    (width, height): (u32, u32),
    scale: f64,
    frame_delay: Duration,
    shape: D,
    mut draw: impl FnMut(
        &DrawingArea<BitMapBackend<'_>, Shift>,
        [ArrayView<'_, Complex<f64>, D>; N],
        &[PathBuf; N],
    ) -> Result<()>,
) -> Result<()> {
    validate_mp4_path(path)?;
    let snapshots = snapshots::<N>(directory)?;
    let mut psi = std::array::from_fn(|_| Array::zeros(shape.clone()));
    let caption_height =
        ((style::TICK_FONT_SIZE + style::MARGIN_TOP) * scale).ceil() as u32;
    let height = height
        .checked_add(caption_height)
        .ok_or_else(|| plot_error("plot dimensions are too large"))?;
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|pixels| (pixels as usize).checked_mul(3))
        .ok_or_else(|| plot_error("plot dimensions are too large"))?;
    let mut buffer = vec![0; frame_bytes];
    let text_style =
        TextStyle::from((style::FONT_FAMILY, style::TICK_FONT_SIZE * scale))
            .color(&style::AXIS_COLOR)
            .pos(Pos::new(HPos::Center, VPos::Center));

    encode_mp4(path, (width, height), frame_delay, |input| {
        for (iter, paths) in snapshots {
            read_frame(&paths, &mut psi)?;
            {
                let root =
                    BitMapBackend::with_buffer(&mut buffer, (width, height))
                        .into_drawing_area();
                let (caption, plot) = root.split_vertically(caption_height);
                draw(
                    &plot,
                    psi.each_ref().map(|component| component.view()),
                    &paths,
                )?;
                caption.fill(&style::BACKGROUND_COLOR).map_err(plot_error)?;
                caption
                    .draw(&Text::new(
                        format!("Iteration {iter}"),
                        ((width / 2) as i32, (caption_height / 2) as i32),
                        text_style.clone(),
                    ))
                    .map_err(plot_error)?;
            }
            input.write_all(&buffer)?;
        }

        Ok(())
    })
}

fn encode_mp4(
    path: &Path,
    (width, height): (u32, u32),
    frame_delay: Duration,
    write_frames: impl FnOnce(&mut ChildStdin) -> Result<()>,
) -> Result<()> {
    let path = std::path::absolute(path)?;
    let temporary = TemporaryVideo::new(path.parent().unwrap())?;
    let delay_ms =
        ((frame_delay.as_nanos() + 500_000) / 1_000_000).clamp(1, 655_350);
    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
        ])
        .arg(format!("{width}x{height}"))
        .arg("-framerate")
        .arg(format!("1000/{delay_ms}"))
        .args([
            "-i",
            "pipe:0",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "1000",
        ])
        .arg(&temporary.path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("could not start ffmpeg: {error}"),
            )
        })?;

    let mut input = ffmpeg.stdin.take().unwrap();
    let wait = thread::spawn(move || ffmpeg.wait_with_output());
    let result = write_frames(&mut input);
    drop(input);
    let output = wait
        .join()
        .map_err(|_| plot_error("failed to wait for ffmpeg"))??;
    if !output.status.success()
        && (result.is_ok()
            || matches!(&result, Err(SuperGrossError::Io(error)) if error.kind() == io::ErrorKind::BrokenPipe))
    {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(plot_error(format!(
            "ffmpeg exited with {}: {}",
            output.status,
            stderr.trim()
        )));
    }

    result?;
    fs::rename(&temporary.path, path)?;
    Ok(())
}

struct TemporaryVideo {
    directory: PathBuf,
    path: PathBuf,
}

impl TemporaryVideo {
    fn new(parent: &Path) -> io::Result<Self> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);

        loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let directory = parent
                .join(format!(".supergross-video-{}-{id}", std::process::id()));
            match fs::create_dir(&directory) {
                Ok(()) => {
                    return Ok(Self {
                        path: directory.join("video.mp4"),
                        directory,
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

impl Drop for TemporaryVideo {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(&self.directory);
    }
}

fn snapshots<const N: usize>(
    directory: &Path,
) -> Result<Vec<(usize, [PathBuf; N])>> {
    let mut snapshots = BTreeMap::<usize, [Option<PathBuf>; N]>::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(stem) = name
            .to_str()
            .and_then(|name| name.strip_prefix("iter"))
            .and_then(|name| name.strip_suffix(".bin"))
        else {
            continue;
        };
        let (iter, component) =
            snapshot_indices::<N>(stem).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid snapshot filename {}",
                        entry.path().display()
                    ),
                )
            })?;
        let paths =
            snapshots.entry(iter).or_insert_with(|| [const { None }; N]);
        if paths[component].replace(entry.path()).is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "duplicate snapshot at iteration {iter} for component {}",
                    component + 1
                ),
            )
            .into());
        }
    }
    if snapshots.is_empty() {
        return Err(SuperGrossError::InvalidArgument {
            name: "directory",
            reason: "contains no snapshots for this system",
        });
    }

    snapshots
        .into_iter()
        .map(|(iter, paths)| {
            if let Some(component) = paths.iter().position(Option::is_none) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "missing snapshot iter{iter}_c{}.bin",
                        component + 1
                    ),
                )
                .into());
            }
            Ok((iter, paths.map(Option::unwrap)))
        })
        .collect()
}

fn snapshot_indices<const N: usize>(stem: &str) -> Option<(usize, usize)> {
    if N == 1 {
        return Some((parse_index(stem)?, 0));
    }

    let (iteration, component) = stem.rsplit_once("_c")?;
    let component = parse_index(component)?.checked_sub(1)?;
    (component < N).then_some((parse_index(iteration)?, component))
}

fn parse_index(value: &str) -> Option<usize> {
    value
        .parse()
        .ok()
        .filter(|_| value.bytes().all(|byte| byte.is_ascii_digit()))
}

fn read_frame<D: Dimension, const N: usize>(
    paths: &[PathBuf; N],
    psi: &mut [Array<Complex<f64>, D>; N],
) -> Result<()> {
    for (path, component) in paths.iter().zip(psi) {
        read_snapshot(path, component.view_mut())?;
    }

    Ok(())
}

fn validate_densities<const N: usize>(
    paths: &[PathBuf; N],
    maxima: [f64; N],
) -> Result<()> {
    if let Some(i) = maxima.iter().position(|maximum| !maximum.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("non-finite density in {}", paths[i].display()),
        )
        .into());
    }

    Ok(())
}

fn read_snapshot<D: Dimension>(
    path: &Path,
    mut psi: ArrayViewMut<'_, Complex<f64>, D>,
) -> io::Result<()> {
    File::open(path)
        .and_then(|file| read_bin(BufReader::new(file), psi.view_mut()))
        .map_err(|error| {
            io::Error::new(error.kind(), format!("{}: {error}", path.display()))
        })?;
    if psi.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("non-finite order parameter in {}", path.display()),
        ));
    }

    Ok(())
}
