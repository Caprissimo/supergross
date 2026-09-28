use num_complex::Complex;

use supergross::{Condensate, GroundStateMethod, System1D1C};

fn v_trap(x: f64, _t: f64) -> f64 {
    let omega = 1.0;
    0.5 * omega * omega * x * x
}

fn v_int(n: f64, _t: f64) -> f64 {
    let g = 0.0;
    g * n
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
    cond.set_interaction(v_int);
    cond.initialize_psi(gaussian);

    let dt = 1.0e-2;
    let max_iter = 1000;
    let method = GroundStateMethod::SplitStepFourier2Cpu { dt, max_iter };
    cond.set_ground_state_method(method);
    cond.ground_state()?;

    Ok(())
}
