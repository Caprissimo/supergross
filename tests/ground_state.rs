mod ground_state {
    mod split_step_fourier_2_cpu;
    #[cfg(feature = "cuda")]
    mod split_step_fourier_2_gpu;
}
