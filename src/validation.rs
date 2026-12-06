use num_complex::Complex;

use crate::error::{Result, SuperGrossError};

pub(crate) fn axis_point_count(
    name: &'static str,
    exponent: u32,
) -> Result<usize> {
    if exponent == 0 {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be greater than zero",
        });
    }
    if exponent >= usize::BITS - 1 {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "is too large for this platform",
        });
    }

    Ok(1usize << exponent)
}

pub(crate) fn grid_point_count(sizes: &[usize]) -> Result<usize> {
    let count = sizes
        .iter()
        .try_fold(1usize, |count, &size| count.checked_mul(size))
        .ok_or(SuperGrossError::InvalidArgument {
            name: "grid_points_log2",
            reason: "total grid point count overflows usize",
        })?;

    if count > isize::MAX as usize / size_of::<Complex<f64>>() {
        return Err(SuperGrossError::InvalidArgument {
            name: "grid_points_log2",
            reason: "grid array byte size exceeds the platform limit",
        });
    }

    #[cfg(feature = "cuda")]
    if count > u32::MAX as usize {
        return Err(SuperGrossError::InvalidArgument {
            name: "grid_points_log2",
            reason: "total grid point count exceeds the CUDA indexing limit",
        });
    }

    Ok(count)
}

pub(crate) fn positive_finite(name: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be finite and positive",
        });
    }

    Ok(())
}

pub(crate) fn nonnegative_finite(name: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be finite and nonnegative",
        });
    }

    Ok(())
}

pub(crate) fn nonzero_finite_vector3(
    name: &'static str,
    value: (f64, f64, f64),
) -> Result<()> {
    let (x, y, z) = value;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "components must be finite",
        });
    }
    if x == 0.0 && y == 0.0 && z == 0.0 {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be nonzero",
        });
    }

    Ok(())
}

pub(crate) fn positive_usize(name: &'static str, value: usize) -> Result<()> {
    if value == 0 {
        return Err(SuperGrossError::InvalidArgument {
            name,
            reason: "must be positive",
        });
    }

    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn checked_i32(name: &'static str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| SuperGrossError::InvalidArgument {
        name,
        reason: "must fit in a 32-bit signed integer",
    })
}
