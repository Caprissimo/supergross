use std::{f64::consts::PI, time::Instant};

use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate1D2C,
    CondensateConfig1D2C, ConstraintScalarConfig, EvolveMethod,
    GroundStateMethod, MonitorConfig, MonitorInterval, closure,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let nu = 3.0;
    let n = 5000.0;
    let n1 = n / (1.0 + nu);
    let n2 = n1 * nu;
    let mut condensate = Condensate1D2C::new(CondensateConfig1D2C {
        grid_points_log2: 7,
        length: 2.0 * PI,
        normalization: (n1, n2),
        mass: (1.0, 1.0),
    })?;

    let g = 1.2_f64;
    let dg = 0.01 * g;
    let lhy = g.powf(1.5) / PI;
    condensate.set_interaction_gp(
        ComponentId::First,
        closure!(move |(n1, n2), _t| {
            g * n1 + (dg - g) * n2 - lhy * (n1 + n2).sqrt()
        }),
    );
    condensate.set_interaction_gp(
        ComponentId::Second,
        closure!(move |(n1, n2), _t| {
            g * n2 + (dg - g) * n1 - lhy * (n1 + n2).sqrt()
        }),
    );
    condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
        let n = n1 + n2;
        0.5 * g * (n1 * n1 + n2 * n2) + (dg - g) * n1 * n2
            - (2.0 / 3.0) * lhy * n * n.sqrt()
    }));

    condensate.initialize_psi(
        ComponentId::First,
        closure!(|x| {
            let omega = 0.01;
            (-0.5 * omega * x * x).exp()
        }),
    )?;
    condensate.initialize_psi(
        ComponentId::Second,
        closure!(|x| {
            let omega = 0.01;
            (-0.5 * omega * x * x).exp()
        }),
    )?;

    condensate.set_ground_state_momentum(ConstraintScalarConfig {
        target: 0.1,
        tolerance: Some(1.0e-6),
        penalty_strength: 2.0,
        multiplier_rate: 2.0,
    })?;

    let mut ground_state_monitor = MonitorConfig::default();
    ground_state_monitor.print_custom = MonitorInterval::EveryNIterations(1000);
    condensate.set_ground_state_monitor(ground_state_monitor)?;
    condensate.set_ground_state_formatter(|info, observables| {
        let progress = format!("{}/{}", info.iter, info.max_iter);
        let width = 2 * info.max_iter.to_string().len() + 1;
        let residual = observables
            .component1
            .residual_constraint
            .unwrap()
            .max(observables.component2.residual_constraint.unwrap());
        let n1 = observables.component1.norm_sqr;
        let n2 = observables.component2.norm_sqr;
        let mean_momentum = (observables.component1.momentum * n1
            + observables.component2.momentum * n2)
            / (n1 + n2);
        format!(
            "iteration {progress:<width$}  residual = {:.6e}  \
            p = {:.6e}  dt = {:.2e}",
            residual, mean_momentum, info.dt
        )
    })?;

    let dt = 4.0e-4;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-6,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
    });
    let ground_state_method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 50000,
        convergence,
    };
    condensate.set_ground_state_method(ground_state_method)?;
    println!("Imaginary-time propagation");
    let status = condensate.ground_state()?;
    println!("Convergence status = {status:?}");

    let mut evolve_monitor = MonitorConfig::default();
    evolve_monitor.print_progress = MonitorInterval::EveryNIterations(1000);
    condensate.set_evolve_monitor(evolve_monitor)?;

    let evolve_method = EvolveMethod::SplitStepFourier2Cpu {
        dt: 4.0e-4,
        num_iter: 10000,
    };
    condensate.set_evolve_method(evolve_method)?;
    println!("Real-time propagation");
    condensate.evolve()?;

    println!("{}", condensate.observables(0.0)?);

    condensate.plot_density_and_phase("density_and_phase.png")?;

    println!("Time: {:?}", start.elapsed());

    Ok(())
}
