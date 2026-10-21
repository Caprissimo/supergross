use std::sync::Arc;

use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaSlice, CudaStream};
use ndarray::{Array, Dimension};
use num_complex::Complex;

use crate::error::Result;

use super::super::cpu::component::Component;

fn psi_as_f64_slice<D: Dimension>(psi: &Array<Complex<f64>, D>) -> &[f64] {
    let psi = psi.as_slice().expect("wavefunction is contiguous");
    unsafe {
        std::slice::from_raw_parts(psi.as_ptr().cast::<f64>(), psi.len() * 2)
    }
}

fn psi_as_f64_slice_mut<D: Dimension>(
    psi: &mut Array<Complex<f64>, D>,
) -> &mut [f64] {
    let psi = psi.as_slice_mut().expect("wavefunction is contiguous");
    unsafe {
        std::slice::from_raw_parts_mut(
            psi.as_mut_ptr().cast::<f64>(),
            psi.len() * 2,
        )
    }
}

pub(crate) fn copy_psi_htod<D: Dimension>(
    psi_host: &Array<Complex<f64>, D>,
    psi_dev: &mut CudaSlice<double2>,
    stream: &Arc<CudaStream>,
) -> Result<()> {
    let mut psi_dev =
        unsafe { psi_dev.transmute_mut::<f64>(psi_dev.len() * 2) }
            .expect("two double values per complex value");
    stream.memcpy_htod(psi_as_f64_slice(psi_host), &mut psi_dev)?;

    Ok(())
}

pub(crate) fn copy_psi_dtoh<D: Dimension>(
    psi_dev: &CudaSlice<double2>,
    psi_host: &mut Array<Complex<f64>, D>,
    stream: &Arc<CudaStream>,
) -> Result<()> {
    let psi_dev = unsafe { psi_dev.transmute::<f64>(psi_dev.len() * 2) }
        .expect("two double values per complex value");
    stream.memcpy_dtoh(&psi_dev, psi_as_f64_slice_mut(psi_host))?;

    Ok(())
}

pub(crate) struct ComponentGpu {
    pub(crate) psi: CudaSlice<double2>,
    pub(crate) normalization: f64,
    pub(crate) mass_inv: f64,
    pub(crate) v_ext: String,
    pub(crate) v_int: String,
}

impl ComponentGpu {
    pub(crate) fn new<D: Dimension, Ext, Int>(
        comp: &Component<D, Ext, Int>,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let mut psi = unsafe { stream.alloc::<double2>(comp.psi.len())? };
        copy_psi_htod(&comp.psi, &mut psi, stream)?;

        Ok(Self {
            psi,
            normalization: comp.normalization,
            mass_inv: comp.mass_inv,
            v_ext:
                "__device__ double v_ext(double x, double time) { return 0.0; }"
                    .into(),
            v_int:
                "__device__ double v_int(double n, double time) { return 0.0; }"
                    .into(),
        })
    }
}
