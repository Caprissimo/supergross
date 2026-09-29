use num_complex::Complex;

use supergross::{Condensate, GroundStateMethod, System1D1C};

const G: f64 = 0.0;

fn v_trap(x: f64, _t: f64) -> f64 {
    let omega = 1.0;
    0.5 * omega * omega * x * x
}

fn gaussian(x: f64) -> Complex<f64> {
    let omega = 1.0;
    Complex::new((-0.5 * omega * x * x).exp(), 0.0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nx_pow = 7;
    let lx = 1.0;
    let norm = 1.0;
    let mass = 1.0;
    let mut cond = Condensate::<System1D1C>::new(nx_pow, lx, norm, mass);

    cond.set_trap(v_trap);

    let g = 0.0;
    cond.set_interaction_potential(move |n, _t| g * n);
    cond.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);

    cond.initialize_psi(gaussian);

    let dt = 1.0e-2;
    let max_iter = 1000;
    let method = GroundStateMethod::SplitStepFourier2Cpu { dt, max_iter };
    cond.set_ground_state_method(method);
    cond.ground_state()?;

    Ok(())
}
