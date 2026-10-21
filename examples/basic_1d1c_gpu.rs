use std::time::Instant;

use supergross::{
    Condensate, GroundStateMethod, ResidualConvergence, System1D1C,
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
    let normalization = 1.0;
    let mass = 1.0;
    let mut condensate =
        Condensate::<System1D1C>::new(nx_pow, lx, normalization, mass)?;

    condensate.set_trap(v_trap);
    condensate.set_trap_gpu(
        r#"
        __device__ double v_ext(double x, double time) {
            double omega = 1.0;
            return 0.5 * omega * omega * x * x;
        }
        "#,
    );

    let g = 31.371;
    condensate.set_interaction_potential(move |n, _t| g * n);
    condensate.set_interaction_potential_gpu(
        r#"
        __device__ double v_int(double n, double time) {
            double g = 31.371;
            return g * n;
        }
        "#,
    );
    condensate.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);

    condensate.initialize_psi(gaussian)?;

    let dt = 1.0e-2;
    let max_iter = 10000;
    let convergence = Some(ResidualConvergence {
        tolerance: 1.0e-4,
        check_interval: dt,
        adaptive: true,
    });
    let method = GroundStateMethod::SplitStepFourier2Gpu {
        dt,
        max_iter,
        convergence,
    };
    condensate.set_ground_state_method(method)?;

    condensate.ground_state()?;

    let observables = condensate.observables(0.0);
    let elapsed = start.elapsed();
    println!("Time: {elapsed:?}");
    println!("{observables}");

    Ok(())
}
