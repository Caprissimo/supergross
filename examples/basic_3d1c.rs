use std::time::Instant;

use supergross::{
    Condensate, GroundStateMethod, ResidualConvergence, System3D1C,
};

fn v_trap((x, y, z): (f64, f64, f64), _t: f64) -> f64 {
    let omega = 1.0;
    0.5 * omega * omega * (x * x + y * y + z * z)
}

fn gaussian((x, y, z): (f64, f64, f64)) -> f64 {
    let omega = 0.4;
    (-0.5 * omega * (x * x + y * y + z * z)).exp()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let nx_pow = 5;
    let ny_pow = 5;
    let nz_pow = 5;
    let lx = 16.0;
    let ly = 16.0;
    let lz = 16.0;
    let normalization = 1.0;
    let mass = 1.0;
    let mut condensate = Condensate::<System3D1C>::new(
        (nx_pow, ny_pow, nz_pow),
        (lx, ly, lz),
        normalization,
        mass,
    )?;

    condensate.set_trap(v_trap);

    let g = 12.5484;
    condensate.set_interaction_potential(move |n, _t| g * n);
    condensate.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);

    condensate.initialize_psi(gaussian)?;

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
