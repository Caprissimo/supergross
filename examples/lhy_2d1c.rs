use std::time::{Duration, Instant};

use num_complex::Complex;
use supergross::{
    AdaptiveResidualConvergence, Condensate2D1C, CondensateConfig2D1C,
    EvolveMethod, GroundStateMethod, MonitorConfig, MonitorInterval, closure,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let mut condensate = Condensate2D1C::new(CondensateConfig2D1C {
        grid_points_log2: (8, 8),
        lengths: (80.0, 80.0),
        normalization: 1000.0,
        mass: 1.0,
    })?;

    let omega = 0.04;
    condensate.set_trap(closure!(move |(x, y), _t| {
        0.5 * omega * omega * (x * x + y * y)
    }));

    condensate.set_interaction_gp(closure!(|n, _t| n * (n + 1.0e-300).ln()));
    condensate.set_interaction_energy_density(closure!(|n, _t| {
        0.5 * n * n * ((n + 1.0e-300).ln() - 0.5)
    }));

    condensate.initialize_psi(closure!(move |(x, y)| {
        let gaussian = (-0.5 * omega * (x * x + y * y)).exp();
        let weight = omega.powf(1.5) / 6.0_f64.sqrt();
        let re = x.powf(3.0) - 3.0 * x * y.powf(2.0);
        let im = 3.0 * x.powf(2.0) * y - y.powf(3.0);

        Complex::new(gaussian * (1.0 + weight * re), gaussian * weight * im)
    }))?;

    let mut ground_state_monitor = MonitorConfig::default();
    ground_state_monitor.print_custom = MonitorInterval::EveryNIterations(1000);
    condensate.set_ground_state_monitor(ground_state_monitor)?;
    condensate.set_ground_state_formatter(|info, observables| {
        let progress = format!("{}/{}", info.iter, info.max_iter);
        let width = 2 * info.max_iter.to_string().len() + 1;
        format!(
            "iteration {progress:<width$} residual = {:.6e}  L = {:.6e}  dt = {:.2e}",
            observables.residual, observables.angular_momentum, info.dt
        )
    })?;

    condensate.set_rotating_frame(move |_t| 0.5125 * omega)?;

    let dt = 1.0e-1;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-5,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-7,
        floor_margin: 1.25,
    });
    let method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter: 50000,
        convergence,
    };
    condensate.set_ground_state_method(method)?;
    println!("Imaginary-time propagation");
    let status = condensate.ground_state()?;
    println!("Convergence status = {status:?}");

    condensate.clear_rotating_frame();
    condensate.set_trap(closure!(move |(x, y), t| {
        let release_time = 100.0;
        let fraction = 1.0 - t / release_time;
        let omega_t = 0.5 * omega * (fraction + fraction.abs());
        0.5 * omega_t * omega_t * (x * x + y * y)
    }));

    let mut evolve_monitor = MonitorConfig::default();
    evolve_monitor.print_progress = MonitorInterval::EveryNIterations(1000);
    evolve_monitor.record_order_parameter =
        MonitorInterval::EveryNIterations(200);
    condensate.set_evolve_monitor(evolve_monitor)?;

    let num_iter = 20000;
    condensate.set_evolve_method(EvolveMethod::SplitStepFourier2Gpu {
        dt: 3.0e-2,
        num_iter,
    })?;
    println!("Real-time propagation");
    condensate.evolve()?;

    println!("{}", condensate.observables(condensate.real_time())?);

    condensate.plot_density_and_phase("density_and_phase.png")?;
    condensate.animate_density_and_phase(
        condensate.last_evolve_recording_dir().unwrap(),
        "density_and_phase.mp4",
        Duration::from_millis(50),
    )?;

    println!("Time: {:?}", start.elapsed());

    Ok(())
}
