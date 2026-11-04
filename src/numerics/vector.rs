use crate::error::Result;
use crate::validation::nonzero_finite_vector3;

pub(crate) fn normalize_vector3(
    name: &'static str,
    vector: (f64, f64, f64),
) -> Result<(f64, f64, f64)> {
    nonzero_finite_vector3(name, vector)?;

    let (x, y, z) = vector;
    let scale = x.abs().max(y.abs()).max(z.abs());
    let (x, y, z) = (x / scale, y / scale, z / scale);
    let norm = x.hypot(y).hypot(z);

    Ok((x / norm, y / norm, z / norm))
}
