use std::time::Instant;

use supergross::{
    AdaptiveResidualConvergence, ComponentId, Condensate3D2C,
    CondensateConfig3D2C, GroundStateMethod, MonitorConfig, MonitorInterval,
    closure,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let mut condensate = Condensate3D2C::new(CondensateConfig3D2C {
        grid_points_log2: (6, 6, 6),
        lengths: (16.0, 16.0, 16.0),
        normalization: (1.0, 1.0),
        mass: (1.0, 1.0),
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

    let g11 = 1.0;
    let g22 = 1.0;
    let g12 = 1.0;
    condensate.set_interaction_gp(
        ComponentId::First,
        closure!(move |(n1, n2), _t| g11 * n1 + g12 * n2),
    );
    condensate.set_interaction_gp(
        ComponentId::Second,
        closure!(move |(n1, n2), _t| g22 * n2 + g12 * n1),
    );
    condensate.set_interaction_energy_density(closure!(move |(n1, n2), _t| {
        0.5 * g11 * n1 * n1 + 0.5 * g22 * n2 * n2 + g12 * n1 * n2
    }));

    condensate.initialize_psi(
        ComponentId::First,
        closure!(|(x, y, z)| {
            let omega = 1.0;
            (-0.5 * omega * (x * x + y * y + z * z)).exp()
        }),
    )?;
    condensate.initialize_psi(
        ComponentId::Second,
        closure!(|(x, y, z)| {
            let omega = 1.0;
            (-0.5 * omega * (x * x + y * y + z * z)).exp()
        }),
    )?;

    let mut monitor = MonitorConfig::default();
    monitor.print_progress = MonitorInterval::EveryNIterations(100);
    condensate.set_ground_state_monitor(monitor)?;

    let dt = 2.0e-2;
    let convergence = Some(AdaptiveResidualConvergence {
        tolerance: 1.0e-4,
        check_interval: 10.0 * dt,
        history_size: 32,
        step_reduction_factor: 0.5,
        max_relative_variation: 1.0e-6,
        floor_margin: 1.25,
    });
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter: 1000,
        convergence,
    };
    condensate.set_ground_state_method(method)?;
    condensate.ground_state()?;

    println!("{}", condensate.observables(0.0)?);

    println!("Time: {:?}", start.elapsed());

    Ok(())
}
