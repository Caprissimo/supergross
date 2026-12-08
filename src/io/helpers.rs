use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use ndarray::{Array, ArrayView, ArrayViewMut, Axis, Dimension, RemoveAxis};
use num_complex::Complex;

use crate::error::{Result, SuperGrossError};
use crate::numerics::normalize_component_cpu;

pub(super) fn read_order_parameter<D: Dimension>(
    path: impl AsRef<Path>,
    psi: &mut Array<Complex<f64>, D>,
    measure: f64,
    normalization: f64,
) -> Result<()> {
    let path = path.as_ref();
    let binary = match path.extension().and_then(|extension| extension.to_str())
    {
        Some("txt") => false,
        Some("bin") => true,
        _ => {
            return Err(SuperGrossError::InvalidArgument {
                name: "path",
                reason: "expected a .txt or .bin extension",
            });
        }
    };

    let reader = BufReader::new(File::open(path)?);
    if binary {
        read_bin(reader, psi.view_mut())?;
    } else {
        read_txt(reader, psi.view_mut())?;
    }

    normalize_component_cpu(psi, measure, normalization)
}

pub(super) fn write_order_parameter_plane<D: RemoveAxis>(
    path: impl AsRef<Path>,
    psi: ArrayView<'_, Complex<f64>, D>,
    plane: Option<(Axis, usize)>,
) -> Result<()> {
    match plane {
        Some((axis, index)) => {
            write_order_parameter(path, psi.index_axis_move(axis, index))
        }
        None => write_order_parameter(path, psi),
    }
}

pub(super) fn write_order_parameter<D: Dimension>(
    path: impl AsRef<Path>,
    psi: ArrayView<'_, Complex<f64>, D>,
) -> Result<()> {
    let path = path.as_ref();
    let binary = match path.extension().and_then(|extension| extension.to_str())
    {
        Some("txt") => false,
        Some("bin") => true,
        _ => {
            return Err(SuperGrossError::InvalidArgument {
                name: "path",
                reason: "expected a .txt or .bin extension",
            });
        }
    };

    let mut writer = BufWriter::new(File::create(path)?);
    if binary {
        write_bin(&mut writer, psi)?;
    } else {
        write_txt(&mut writer, psi)?;
    }
    writer.flush()?;

    Ok(())
}

pub(crate) fn read_bin<D: Dimension>(
    mut reader: impl BufRead,
    mut psi: ArrayViewMut<'_, Complex<f64>, D>,
) -> io::Result<()> {
    let mut parts = [[0; 8]; 2];
    for value in psi.iter_mut() {
        for part in &mut parts {
            reader.read_exact(part)?;
        }
        *value = Complex::new(
            f64::from_le_bytes(parts[0]),
            f64::from_le_bytes(parts[1]),
        );
    }
    if !reader.fill_buf()?.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes after order-parameter values",
        ));
    }

    Ok(())
}

pub(super) fn write_bin<D: Dimension>(
    mut writer: impl Write,
    psi: ArrayView<'_, Complex<f64>, D>,
) -> Result<()> {
    for value in psi.iter() {
        writer.write_all(&value.re.to_le_bytes())?;
        writer.write_all(&value.im.to_le_bytes())?;
    }

    Ok(())
}

pub(super) fn read_txt<D: Dimension>(
    reader: impl BufRead,
    mut psi: ArrayViewMut<'_, Complex<f64>, D>,
) -> Result<()> {
    let mut values = psi.iter_mut();
    for line in reader.lines() {
        let line = line?;
        let value = values.next().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "too many order-parameter values",
            )
        })?;
        let mut fields = line.split_whitespace();
        let mut parts = [0.0; 2];
        for part in &mut parts {
            let field = fields.next().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected real and imaginary parts on each line",
                )
            })?;
            *part = field.parse::<f64>().map_err(|error| {
                io::Error::new(io::ErrorKind::InvalidData, error)
            })?;
        }
        if fields.next().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected only real and imaginary parts on each line",
            )
            .into());
        }
        *value = Complex::new(parts[0], parts[1]);
    }
    if values.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "too few order-parameter values",
        )
        .into());
    }

    Ok(())
}

pub(super) fn write_txt<D: Dimension>(
    mut writer: impl Write,
    psi: ArrayView<'_, Complex<f64>, D>,
) -> Result<()> {
    for value in psi.iter() {
        writeln!(writer, "{:.17e} {:.17e}", value.re, value.im)?;
    }

    Ok(())
}
