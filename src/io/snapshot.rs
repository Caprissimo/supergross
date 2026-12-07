use std::path::Path;

use ndarray::Dimension;

#[cfg(feature = "cuda")]
use crate::components::ComponentsGpu;
use crate::components::{OneComponent, TwoComponents};
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System;

use super::helpers::write_order_parameter;

pub(crate) trait WriteSnapshot {
    fn write_snapshot(&mut self, directory: &Path, iter: usize) -> Result<()>;
}

trait WriteComponentSnapshot {
    fn write_snapshot(&self, directory: &Path, iter: usize) -> Result<()>;
}

impl<D: Dimension, T, I> WriteComponentSnapshot for OneComponent<D, T, I> {
    fn write_snapshot(&self, directory: &Path, iter: usize) -> Result<()> {
        write_order_parameter(
            directory.join(format!("iter{iter}.bin")),
            self.c1.psi.view(),
        )
    }
}

impl<D: Dimension, T, I> WriteComponentSnapshot for TwoComponents<D, T, I> {
    fn write_snapshot(&self, directory: &Path, iter: usize) -> Result<()> {
        write_order_parameter(
            directory.join(format!("iter{iter}_c1.bin")),
            self.c1.psi.view(),
        )?;
        write_order_parameter(
            directory.join(format!("iter{iter}_c2.bin")),
            self.c2.psi.view(),
        )
    }
}

#[cfg(not(feature = "cuda"))]
impl<S: System> WriteSnapshot for Condensate<S>
where
    S::Components: WriteComponentSnapshot,
{
    fn write_snapshot(&mut self, directory: &Path, iter: usize) -> Result<()> {
        self.comps.write_snapshot(directory, iter)
    }
}

#[cfg(feature = "cuda")]
impl<S: System> WriteSnapshot for Condensate<S>
where
    S::Components: WriteComponentSnapshot,
    S::ComponentsGpu: ComponentsGpu<S::Components>,
{
    fn write_snapshot(&mut self, directory: &Path, iter: usize) -> Result<()> {
        self.sync_cpu()?;
        self.comps.write_snapshot(directory, iter)
    }
}
