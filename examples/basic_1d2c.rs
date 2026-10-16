use std::time::Instant;

use supergross::{
    ComponentId, Condensate, GroundStateMethod, ResidualConvergence, System1D2C,
};

fn v_trap(x: f64, _t: f64) -> f64 {
    let omega = 1.0;
    0.5 * omega * omega * x * x
}

fn gaussian(x: f64) -> f64 {
    let omega = 0.4;
    (-0.5 * omega * x * x).exp()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let nx_pow = 7;
    let lx = 16.0;
    let normalization1 = 1.0;
    let normalization2 = 1.0;
    let mass1 = 1.0;
    let mass2 = 1.0;
    let mut condensate = Condensate::<System1D2C>::new(
        nx_pow,
        lx,
        (normalization1, normalization2),
        (mass1, mass2),
    )?;

    condensate.set_trap(ComponentId::First, v_trap);
    condensate.set_trap(ComponentId::Second, v_trap);

    let g11 = 31.371;
    let g22 = 31.371;
    let g12 = 0.0;
    condensate
        .set_interaction_potential(ComponentId::First, move |(n1, n2), _t| {
            g11 * n1 + g12 * n2
        });
    condensate
        .set_interaction_potential(ComponentId::Second, move |(n1, n2), _t| {
            g22 * n2 + g12 * n1
        });
    condensate.set_interaction_energy_density(move |(n1, n2), _t| {
        0.5 * (g11 * n1 * n1 + g22 * n2 * n2 + g12 * n1 * n2)
    });

    condensate.initialize_psi(ComponentId::First, gaussian)?;
    condensate.initialize_psi(ComponentId::Second, gaussian)?;

    let dt = 1.0e-2;
    let max_iter = 10000;
    let convergence = Some(ResidualConvergence {
        tolerance: 1.0e-4,
        check_interval: dt,
        adaptive: true,
    });
    let method = GroundStateMethod::SplitStepFourier2Cpu {
        dt,
        max_iter,
        convergence,
    };
    condensate.set_ground_state_method(method)?;

    condensate.ground_state()?;

    // let observables = condensate.observables(0.0);
    let elapsed = start.elapsed();
    println!("Time: {elapsed:?}");
    // println!("{observables}");

    Ok(())
}
