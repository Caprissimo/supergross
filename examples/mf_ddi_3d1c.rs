use std::time::Instant;

use supergross::{
    AdaptiveResidualConvergence, Condensate, CondensateConfig3D1C,
    GroundStateMethod, MonitorConfig, MonitorInterval, System3D1C, closure,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let nx_pow = 6;
    let ny_pow = nx_pow;
    let nz_pow = nx_pow;
    let lx = 16.0;
    let ly = lx;
    let lz = lx;
    let normalization = 1.0;
    let mass = 1.0;
    let mut condensate = Condensate::<System3D1C>::new(CondensateConfig3D1C {
        grid_points_log2: (nx_pow, ny_pow, nz_pow),
        lengths: (lx, ly, lz),
        normalization,
        mass,
    })?;

    condensate.set_trap(closure!(|(x, y, z), _t| {
        let omega = 1.0;
        let lambda = 0.5;
        0.5 * omega * omega * (x * x + y * y + lambda * lambda * z * z)
    }));

    let g = 0.0;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate
        .set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));

    condensate.set_interaction_dipolar(
        |_t| 1.0 * 4.0 * std::f64::consts::PI / 3.0,
        |_t| (0.0, 0.0, 1.0),
    )?;

    condensate.initialize_psi(closure!(|(x, y, z)| {
        let omega = 1.0;
        let lambda = 0.5;
        (-0.5 * omega * (x * x + y * y + lambda * z * z)).exp()
    }))?;

    let dt = 1.0e-2;
    let max_iter = 1000;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-4,
        check_interval: dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
    });
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter,
        convergence,
    };

    condensate.set_ground_state_method(method)?;
    condensate.set_ground_state_monitor(MonitorConfig {
        print_progress: MonitorInterval::Never,
        print_custom: MonitorInterval::EveryNIterations(100),
        print_observables: MonitorInterval::Never,
        record_observables: MonitorInterval::Never,
    })?;
    condensate.set_ground_state_formatter(|info, observables| {
        let progress = format!("{}/{}", info.iter, info.max_iter);
        let width = 2 * info.max_iter.to_string().len() + 1;
        format!(
            "iteration {progress:<width$} residual = {:.6e}  dt={:.1e}",
            observables.residual, info.dt
        )
    })?;

    condensate.ground_state()?;

    let observables = condensate.observables(0.0)?;
    println!("{observables}");
    let elapsed = start.elapsed();
    println!("Time: {elapsed:?}");

    Ok(())
}
