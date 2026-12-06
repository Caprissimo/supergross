use crate::components::ComponentsGpu;
use crate::condensate::Condensate;
use crate::error::Result;
use crate::system::System;

impl<S: System> Condensate<S>
where
    S::ComponentsGpu: ComponentsGpu<S::Components>,
{
    pub(super) fn prepare_order_parameter_read(
        &mut self,
        preserve_other_components: bool,
    ) -> Result<()> {
        if preserve_other_components {
            self.sync_cpu()?;
        }
        self.gpu.state.dirty_cpu();

        self.gpu.state.clear_normalization_error_gpu()
    }
}
