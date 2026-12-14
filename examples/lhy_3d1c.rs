use std::{f64::consts::PI, time::Instant};

use supergross::{
    AdaptiveResidualConvergence, AxisScale, Condensate3D1C,
    CondensateConfig3D1C, GroundStateMethod, MonitorConfig, MonitorInterval,
    Slice, closure,
    constants::{ATOMIC_MASS_CONSTANT, BOHR_RADIUS, HBAR},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let dy_mass_kg = 164.0 * ATOMIC_MASS_CONSTANT;
    let length_unit = 130.8 * BOHR_RADIUS;
    let time_unit = dy_mass_kg * length_unit * length_unit / HBAR;
    let omega = 2.0 * PI * 1000.0 * time_unit;
    let radius = 1.0e-6 / length_unit;
    let lambda = 1.7;

    let epsilon_dd = 2.01;
    let a = 1.0 / epsilon_dd;
    let g = 4.0 * PI * a;
    let g_dd = 4.0 * PI;
    let gamma = (128.0 * PI.sqrt() / 3.0)
        * a.powf(2.5)
        * (1.0 + 1.5 * epsilon_dd * epsilon_dd);

    let mut condensate = Condensate3D1C::new(CondensateConfig3D1C {
        grid_points_log2: (7, 7, 6),
        lengths: (800.0, 800.0, 800.0),
        normalization: 10000.0,
        mass: 1.0,
    })?;

    condensate.set_trap(closure!(move |(x, y, z), _t| {
        let rho = (x * x + y * y).sqrt();
        0.5 * omega
            * omega
            * ((rho - radius) * (rho - radius) + lambda * lambda * z * z)
    }));

    condensate.set_interaction_gp(closure!(
        move |n, _t| g * n + gamma * n * n.sqrt()
    ));
    condensate.set_interaction_energy_density(closure!(move |n, _t| {
        n * n * (0.5 * g + 0.4 * gamma * n.sqrt())
    }));
    condensate.set_interaction_dipolar(move |_t| g_dd, |_t| (0.0, 0.0, 1.0))?;

    condensate.initialize_psi(closure!(move |(x, y, z)| {
        let rho = (x * x + y * y).sqrt();
        (-0.5 * omega * ((rho - radius) * (rho - radius) + lambda * z * z))
            .exp()
    }))?;

    let mut ground_state_monitor = MonitorConfig::default();
    ground_state_monitor.print_custom = MonitorInterval::EveryNIterations(500);
    ground_state_monitor.record_observables =
        MonitorInterval::EveryNIterations(50);
    condensate.set_ground_state_monitor(ground_state_monitor)?;
    condensate.set_ground_state_formatter(|info, observables| {
        let progress = format!("{}/{}", info.iter, info.max_iter);
        let width = 2 * info.max_iter.to_string().len() + 1;
        format!(
            "iteration {progress:<width$} residual = {:.6e}  dt = {:.2e}",
            observables.residual, info.dt
        )
    })?;

    let dt = 1.0e1;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-6,
        check_interval: 10.0 * dt,
        history_size: 16,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-3,
        floor_margin: 1.25,
    });
    let method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter: 15000,
        convergence,
    };
    condensate.set_ground_state_method(method)?;
    let status = condensate.ground_state()?;
    println!("Convergence status = {status:?}");

    println!("{}", condensate.observables(0.0)?);

    condensate.plot_density_slice("density.svg", Slice::Xy { z: 0.0 })?;

    condensate.plot_ground_state_records(
        "residual.svg",
        ("Iteration", |info, _| info.iter as f64, AxisScale::Linear),
        (
            "Residual",
            |_, observables| observables.residual,
            AxisScale::Log,
        ),
    )?;

    println!("Time: {:?}", start.elapsed());

    Ok(())
}
