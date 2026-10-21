use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use crate::error::Result;

pub(crate) fn build_kinetic_operator(
    p: &CudaSlice<f64>,
    operator: &mut CudaSlice<f64>,
    step: f64,
    mass_inv: f64,
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    config: LaunchConfig,
) -> Result<()> {
    let n_inv = 1.0 / p.len() as f64;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(p)
            .arg(operator)
            .arg(&step)
            .arg(&mass_inv)
            .arg(&n_inv)
            .launch(config)?;
    }

    Ok(())
}
