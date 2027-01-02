use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

const WARM_UP_MS: u64 = 100;
const MEASUREMENT_MS: u64 = 500;
const SAMPLE_SIZE: usize = 10;
const NRESAMPLES: usize = 10_000;

mod evolve;
mod ground_state;
mod setup;
mod ssf2;

criterion_group! {
    name = algos;
    config = Criterion::default()
        .without_plots()
        .warm_up_time(Duration::from_millis(WARM_UP_MS))
        .measurement_time(Duration::from_millis(MEASUREMENT_MS))
        .sample_size(SAMPLE_SIZE)
        .nresamples(NRESAMPLES);
    targets = ground_state::bench, evolve::bench
}
criterion_main!(algos);
