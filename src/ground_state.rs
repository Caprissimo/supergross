mod split_step_fourier_2_cpu;
mod sys_1d1c;

pub enum GroundStateMethod {
    SplitStepFourier2Cpu {
        dt: f64,
        max_iter: usize,
        stopping: Option<(f64, usize)>,
    },
}
