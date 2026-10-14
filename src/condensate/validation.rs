use crate::error::{Result, SupergrossError};

pub(super) fn axis_point_count(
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

pub(super) fn positive_finite(name: &'static str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(SupergrossError::InvalidArgument {
            name,
            reason: "must be finite and positive",
        });
    }

    Ok(())
}
