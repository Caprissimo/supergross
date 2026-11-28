use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use crate::error::Result;

pub(crate) const TRANSPOSE_TILE_SIZE: u32 = 32;
const BLOCK_ROWS: u32 = 8;

pub(super) fn transpose_into(
    input: &CudaSlice<double2>,
    output: &mut CudaSlice<double2>,
    shape: (usize, usize, usize),
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
) -> Result<()> {
    let (slabs, rows, cols) = (shape.0 as u32, shape.1 as u32, shape.2 as u32);
    let tiles = slabs
        * rows.div_ceil(TRANSPOSE_TILE_SIZE)
        * cols.div_ceil(TRANSPOSE_TILE_SIZE);
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(input)
            .arg(output)
            .arg(&rows)
            .arg(&cols)
            .launch(LaunchConfig {
                grid_dim: (tiles, 1, 1),
                block_dim: (TRANSPOSE_TILE_SIZE, BLOCK_ROWS, 1),
                shared_mem_bytes: 0,
            })?;
    }

    Ok(())
}
