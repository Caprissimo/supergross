use std::path::Path;

use ndarray::{Axis, RemoveAxis};

#[cfg(feature = "cuda")]
use crate::components::ComponentsGpu;
use crate::components::{OneComponent, TwoComponents};
use crate::condensate::{Condensate, Slice};
use crate::error::Result;
use crate::grid::{Grid1D, Grid2D, Grid3D};
use crate::system::System;

use super::helpers::write_order_parameter_plane;

pub(crate) trait WriteSnapshot {
    fn write_snapshot(&mut self, directory: &Path, iter: usize) -> Result<()>;
}

trait SnapshotGrid {
    fn snapshot_plane(
        &self,
        _: Option<Slice>,
    ) -> Result<Option<(Axis, usize)>> {
        Ok(None)
    }
}

impl SnapshotGrid for Grid1D {}
impl SnapshotGrid for Grid2D {}

impl SnapshotGrid for Grid3D {
    fn snapshot_plane(
        &self,
        slice: Option<Slice>,
    ) -> Result<Option<(Axis, usize)>> {
        slice.map(|slice| slice.axis_index(self)).transpose()
    }
}

trait WriteComponentSnapshot {
    fn write_snapshot(
        &self,
        directory: &Path,
        iter: usize,
        plane: Option<(Axis, usize)>,
    ) -> Result<()>;
}

impl<D: RemoveAxis, T, I> WriteComponentSnapshot for OneComponent<D, T, I> {
    fn write_snapshot(
        &self,
        directory: &Path,
        iter: usize,
        plane: Option<(Axis, usize)>,
    ) -> Result<()> {
        write_order_parameter_plane(
            directory.join(format!("iter{iter}.bin")),
            self.c1.psi.view(),
            plane,
        )
    }
}

impl<D: RemoveAxis, T, I> WriteComponentSnapshot for TwoComponents<D, T, I> {
    fn write_snapshot(
        &self,
        directory: &Path,
        iter: usize,
        plane: Option<(Axis, usize)>,
    ) -> Result<()> {
        write_order_parameter_plane(
            directory.join(format!("iter{iter}_c1.bin")),
            self.c1.psi.view(),
            plane,
        )?;
        write_order_parameter_plane(
            directory.join(format!("iter{iter}_c2.bin")),
            self.c2.psi.view(),
            plane,
        )
    }
}

#[cfg(not(feature = "cuda"))]
impl<S: System> WriteSnapshot for Condensate<S>
where
    S::Grid: SnapshotGrid,
    S::Components: WriteComponentSnapshot,
{
    fn write_snapshot(&mut self, directory: &Path, iter: usize) -> Result<()> {
        let plane = self.grid.snapshot_plane(self.slice)?;
        self.comps.write_snapshot(directory, iter, plane)
    }
}

#[cfg(feature = "cuda")]
impl<S: System> WriteSnapshot for Condensate<S>
where
    S::Grid: SnapshotGrid,
    S::Components: WriteComponentSnapshot,
    S::ComponentsGpu: ComponentsGpu<S::Components>,
{
    fn write_snapshot(&mut self, directory: &Path, iter: usize) -> Result<()> {
        self.sync_cpu()?;
        let plane = self.grid.snapshot_plane(self.slice)?;
        self.comps.write_snapshot(directory, iter, plane)
    }
}
