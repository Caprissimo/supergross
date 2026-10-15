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

pub(crate) fn positive_usize(name: &'static str, value: usize) -> Result<()> {
    if value == 0 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "must be positive",
        });
    }

    Ok(())
}
