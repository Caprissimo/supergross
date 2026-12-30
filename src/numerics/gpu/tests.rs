use std::f64::consts::TAU;
use std::sync::Arc;

use cudarc::cufft::{CudaFft, sys::double2};
use cudarc::driver::{CudaContext, CudaStream};

use crate::condensate::gpu::StateGpu;
use crate::error::{Result, SuperGrossError};
use crate::grid::{Grid1D, Grid1DGpu, Grid2D, Grid2DGpu, Grid3D, Grid3DGpu};
use crate::kernels::{GeneralKernels, Kernels3D1C};

use super::transpose::transpose_into;
use super::{
    component_norm_sqr_unweighted_gpu, fft_3dy_transpose_into_gpu,
    fft_inplace_gpu, fft_into_gpu, ifft_3dy_transpose_into_gpu,
    ifft_inplace_gpu, normalize_component_gpu,
};

#[test]
fn component_norm_sqr_unweighted_basic() -> Result<()> {
    let mut input = [double2 { x: 1.0, y: 2.0 }; 512];
    input[256..].fill(double2 { x: 3.0, y: 4.0 });
    let mut state = StateGpu::new(input.len() as u32, 1)?;
    let general = GeneralKernels::new(&state.context)?;
    let psi = state.stream.clone_htod(&input)?;
    let norm_sqr = component_norm_sqr_unweighted_gpu(
        &psi,
        &mut state.reduction_workspace,
        &state.stream,
        &general,
    )?;

    assert_eq!(state.stream.clone_dtoh(&norm_sqr)?, [256.0 * 30.0]);

    Ok(())
}

#[test]
fn normalize_component_basic() -> Result<()> {
    let input = [double2 { x: 1.0, y: 2.0 }, double2 { x: 2.0, y: 4.0 }];
    let mut state = StateGpu::new(input.len() as u32, 1)?;
    let general = GeneralKernels::new(&state.context)?;
    let mut psi = state.stream.clone_htod(&input)?;

    normalize_component_gpu(&mut psi, 10.0, &mut state, &general)?;
    state.check_normalization_error_gpu()?;

    for (actual, original) in state.stream.clone_dtoh(&psi)?.iter().zip(input) {
        assert_eq!(actual.x, 2.0 * original.x);
        assert_eq!(actual.y, 2.0 * original.y);
    }

    Ok(())
}

#[test]
fn normalize_component_invalid_input() -> Result<()> {
    let mut state = StateGpu::new(1, 1)?;
    let general = GeneralKernels::new(&state.context)?;

    for value in [0.0, f64::NAN, f64::INFINITY] {
        state.clear_normalization_error_gpu()?;
        let mut psi =
            state.stream.clone_htod(&[double2 { x: value, y: 0.0 }])?;
        normalize_component_gpu(&mut psi, 1.0, &mut state, &general)?;

        assert!(matches!(
            state.check_normalization_error_gpu(),
            Err(SuperGrossError::NormalizationFailed { .. })
        ));
    }

    Ok(())
}

#[test]
fn normalize_component_invalid_target() -> Result<()> {
    let mut state = StateGpu::new(1, 1)?;
    let general = GeneralKernels::new(&state.context)?;

    for target in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        state.clear_normalization_error_gpu()?;
        let mut psi = state.stream.clone_htod(&[double2 { x: 1.0, y: 2.0 }])?;
        normalize_component_gpu(&mut psi, target, &mut state, &general)?;

        assert!(matches!(
            state.check_normalization_error_gpu(),
            Err(SuperGrossError::NormalizationFailed { .. })
        ));
    }

    Ok(())
}

#[test]
fn transpose_basic() -> Result<()> {
    let (nx, ny, nz) = (2, 16, 64);
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let kernels = Kernels3D1C::new(&context)?;
    let input: Vec<_> = (0..nx * ny * nz)
        .map(|index| double2 {
            x: index as f64,
            y: -(index as f64),
        })
        .collect();
    let input_gpu = stream.clone_htod(&input)?;
    let mut output_gpu = stream.alloc_zeros(input.len())?;

    transpose_into(
        &input_gpu,
        &mut output_gpu,
        (nx, ny, nz),
        &stream,
        &kernels.transpose_yz,
    )?;
    let output = stream.clone_dtoh(&output_gpu)?;

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let src = (i * ny + j) * nz + k;
                let dst = (i * nz + k) * ny + j;
                assert_eq!(output[dst].x, input[src].x);
                assert_eq!(output[dst].y, input[src].y);
            }
        }
    }

    Ok(())
}

fn plane_wave(phase: f64) -> double2 {
    double2 {
        x: (TAU * phase).cos(),
        y: (TAU * phase).sin(),
    }
}

fn plane_wave_3d(nx: usize, ny: usize, nz: usize) -> Vec<double2> {
    let mut input = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let phase = i as f64 / nx as f64
                    + 2.0 * j as f64 / ny as f64
                    + 3.0 * k as f64 / nz as f64;
                input.push(plane_wave(phase));
            }
        }
    }
    input
}

fn check_fft(
    input: &[double2],
    peak: usize,
    tolerance: f64,
    stream: &Arc<CudaStream>,
    fft: &CudaFft,
) -> Result<()> {
    let scale = input.len() as f64;
    let mut inplace = stream.clone_htod(input)?;
    let mut output = stream.alloc_zeros(input.len())?;

    fft_into_gpu(&inplace, &mut output, stream, fft)?;
    for (actual, expected) in stream.clone_dtoh(&inplace)?.iter().zip(input) {
        assert_eq!((actual.x, actual.y), (expected.x, expected.y));
    }

    fft_inplace_gpu(&mut inplace, stream, fft)?;
    let spectrum = stream.clone_dtoh(&inplace)?;
    for (i, value) in stream.clone_dtoh(&output)?.iter().enumerate() {
        let expected = if i == peak { scale } else { 0.0 };
        assert!((value.x - expected).hypot(value.y) < tolerance);
        assert!(
            (spectrum[i].x - value.x).hypot(spectrum[i].y - value.y) < 1e-12
        );
    }

    ifft_inplace_gpu(&mut inplace, stream, fft)?;
    for (actual, expected) in stream.clone_dtoh(&inplace)?.iter().zip(input) {
        let dx = actual.x - scale * expected.x;
        let dy = actual.y - scale * expected.y;
        assert!(dx.hypot(dy) < tolerance);
    }

    Ok(())
}

#[test]
fn fft_1d_basic() -> Result<()> {
    let nx = 32;
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let grid = Grid1D::new(nx, 1.0);
    let grid_gpu = Grid1DGpu::new(&grid, &stream)?;
    let input: Vec<_> =
        (0..nx).map(|i| plane_wave(i as f64 / nx as f64)).collect();

    check_fft(&input, 1, 1e-12, &stream, &grid_gpu.fft)
}

#[test]
fn fft_2d_basic() -> Result<()> {
    let (nx, ny) = (16, 32);
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let grid = Grid2D::new((nx, ny), (1.0, 1.0));
    let grid_gpu = Grid2DGpu::new(&grid, &stream)?;
    let mut input = Vec::with_capacity(nx * ny);
    for i in 0..nx {
        for j in 0..ny {
            let phase = i as f64 / nx as f64 + 2.0 * j as f64 / ny as f64;
            input.push(plane_wave(phase));
        }
    }

    check_fft(&input, ny + 2, 1e-12, &stream, &grid_gpu.fft)
}

#[test]
fn fft_3d_basic() -> Result<()> {
    let (nx, ny, nz) = (8, 16, 32);
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let grid = Grid3D::new((nx, ny, nz), (1.0, 1.0, 1.0));
    let grid_gpu = Grid3DGpu::new(&grid, &stream)?;
    let input = plane_wave_3d(nx, ny, nz);

    check_fft(&input, (ny + 2) * nz + 3, 1e-11, &stream, &grid_gpu.fft)
}

#[test]
fn fft_3dy_transpose_basic() -> Result<()> {
    let (nx, ny, nz) = (8, 16, 32);
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let grid = Grid3D::new((nx, ny, nz), (1.0, 1.0, 1.0));
    let grid_gpu = Grid3DGpu::new(&grid, &stream)?;
    let kernels = Kernels3D1C::new(&context)?;
    let input = plane_wave_3d(nx, ny, nz);
    let mut data = stream.clone_htod(&input)?;
    let mut transposed = stream.alloc_zeros(input.len())?;

    fft_3dy_transpose_into_gpu(
        &data,
        &mut transposed,
        &stream,
        &grid_gpu,
        &kernels.transpose_yz,
    )?;
    let spectrum = stream.clone_dtoh(&transposed)?;
    for i in 0..nx {
        for k in 0..nz {
            let wave =
                plane_wave(i as f64 / nx as f64 + 3.0 * k as f64 / nz as f64);
            for j in 0..ny {
                let value = spectrum[(i * nz + k) * ny + j];
                let amplitude = if j == 2 { ny as f64 } else { 0.0 };
                let dx = value.x - amplitude * wave.x;
                let dy = value.y - amplitude * wave.y;
                assert!(dx.hypot(dy) < 1e-12);
            }
        }
    }

    ifft_3dy_transpose_into_gpu(
        &mut transposed,
        &mut data,
        &stream,
        &grid_gpu,
        &kernels.transpose_yz,
    )?;
    for (actual, expected) in stream.clone_dtoh(&data)?.iter().zip(input) {
        let dx = actual.x - ny as f64 * expected.x;
        let dy = actual.y - ny as f64 * expected.y;
        assert!(dx.hypot(dy) < 1e-12);
    }

    Ok(())
}
