use crate::error::{Result, SupergrossError};

pub(crate) fn axis_point_count(
    name: &'static str,
    exponent: u32,
) -> Result<usize> {
    if exponent == 0 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "must be greater than zero",
        });
    }
    if exponent >= usize::BITS - 1 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "is too large for this platform",
        });
    }

    Ok(1usize << exponent)
}

pub(crate) fn positive_finite(name: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "must be finite and positive",
        });
    }

    Ok(())
}

pub(crate) fn nonnegative_finite(name: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(SupergrossError::InvalidArgument {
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
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "components must be finite",
        });
    }
    if x == 0.0 && y == 0.0 && z == 0.0 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "must be nonzero",
        });
    }

    Ok(())
}

pub(crate) fn positive_usize(name: &'static str, value: usize) -> Result<()> {
    if value == 0 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "must be positive",
        });
    }

    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn checked_i32(name: &'static str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| SupergrossError::InvalidArgument {
        name,
        reason: "must fit in a 32-bit signed integer",
    })
}
