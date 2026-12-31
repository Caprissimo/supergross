use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

const WARM_UP_SECS: u64 = 1;
const MEASUREMENT_SECS: u64 = 1; // Estimated minimal measurement time
const SAMPLE_SIZE: usize = 10;

mod ground_state;
mod setup;

fn bench(c: &mut Criterion) {
    #[cfg(feature = "plot")]
    plotters::style::register_font(
        "sans-serif",
        plotters::style::FontStyle::Normal,
        include_bytes!("../../src/plot/fonts/cmunrm.ttf"),
    )
    .unwrap_or_else(|_| panic!("invalid embedded Computer Modern font"));

    ground_state::bench(c);
}

criterion_group! {
    name = algos;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(WARM_UP_SECS))
        .measurement_time(Duration::from_secs(MEASUREMENT_SECS))
        .sample_size(SAMPLE_SIZE);
    targets = bench
}
criterion_main!(algos);
