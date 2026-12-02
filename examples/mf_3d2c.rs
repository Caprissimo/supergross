use std::time::Instant;

use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate, CondensateConfig3D2C,
    GroundStateMethod, MonitorConfig, MonitorInterval, System3D2C, closure,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let nx_pow = 6;
    let ny_pow = nx_pow;
    let nz_pow = nx_pow;
    let lx = 16.0;
    let ly = lx;
    let lz = lx;
    let normalization1 = 1.0;
    let normalization2 = normalization1;
    let mass1 = 1.0;
    let mass2 = mass1;
    let mut condensate = Condensate::<System3D2C>::new(CondensateConfig3D2C {
        grid_points_log2: (nx_pow, ny_pow, nz_pow),
        lengths: (lx, ly, lz),
        normalization: (normalization1, normalization2),
        mass: (mass1, mass2),
    })?;

    condensate.set_trap(
        ComponentId::First,
        closure!(|(x, y, z), _t| {
            let omega = 1.0;
            0.5 * omega * omega * (x * x + y * y + z * z)
        }),
    );
    condensate.set_trap(
        ComponentId::Second,
        closure!(|(x, y, z), _t| {
            let omega = 1.0;
            0.5 * omega * omega * (x * x + y * y + z * z)
        }),
    );

    let g11 = 6.0;
    let g22 = 6.0;
    let g12 = 6.5484;
    condensate.set_interaction_gp(
        ComponentId::First,
        closure!(move |(n1, n2), _t| { g11 * n1 + g12 * n2 }),
    );
    condensate.set_interaction_gp(
        ComponentId::Second,
        closure!(move |(n1, n2), _t| { g22 * n2 + g12 * n1 }),
    );
    condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
        0.5 * g11 * n1 * n1 + 0.5 * g22 * n2 * n2 + g12 * n1 * n2
    }));

    condensate.initialize_psi(
        ComponentId::First,
        closure!(|(x, y, z)| {
            let omega = 0.4;
            (-0.5 * omega * (x * x + y * y + z * z)).exp()
        }),
    )?;
    condensate.initialize_psi(
        ComponentId::Second,
        closure!(|(x, y, z)| {
            let omega = 0.4;
            (-0.5 * omega * (x * x + y * y + z * z)).exp()
        }),
    )?;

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
        let residual = observables
            .component1
            .residual
            .max(observables.component2.residual);
        format!(
            "iteration {progress:<width$} residual = {:.6e}  dt={:.1e}",
            residual, info.dt
        )
    })?;

    condensate.ground_state()?;

    let observables = condensate.observables(0.0)?;
    println!("{observables}");
    let elapsed = start.elapsed();
    println!("Time: {elapsed:?}");

    Ok(())
}
