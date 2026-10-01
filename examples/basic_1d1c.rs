use std::time::Instant;

use num_complex::Complex;

use supergross::{Condensate, GroundStateMethod, System1D1C};

fn v_trap(x: f64, _t: f64) -> f64 {
    let omega = 1.0;
    0.5 * omega * omega * x * x
}

fn gaussian(x: f64) -> Complex<f64> {
    let omega = 1.0;
    Complex::new((-0.5 * omega * x * x).exp(), 0.0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nx_pow = 8;
    let lx = 10.0;
    let norm = 1.0;
    let mass = 1.0;
    let mut cond = Condensate::<System1D1C>::new(nx_pow, lx, norm, mass);

    cond.set_trap(v_trap);

    let g = 31.371;
    cond.set_interaction_potential(move |n, _t| g * n);
    cond.set_interaction_energy_density(move |n, _t| 0.5 * g * n * n);

    cond.initialize_psi(gaussian);

    let dt = 5.0e-3;
    let max_iter = 1000;
    let method = GroundStateMethod::SplitStepFourier2Cpu { dt, max_iter };
    cond.set_ground_state_method(method);

    let start = Instant::now();
    cond.ground_state()?;
    let elapsed = start.elapsed();
    println!("Time: {elapsed:?}");

    let kinetic_energy = cond.kinetic_energy();
    let trap_energy = cond.trap_energy(0.0);
    let interaction_energy = cond.interaction_energy(0.0);
    let total_energy = kinetic_energy + trap_energy + interaction_energy;
    let chemical_potential = cond.chemical_potential(0.0);
    let norm = cond.norm();
    println!("Ekin = {kinetic_energy}");
    println!("Eext = {trap_energy}");
    println!("Eint = {interaction_energy}");
    println!("Etot = {total_energy}");
    println!("mu   = {chemical_potential}");
    println!("norm = {norm}");

    let observables = cond.observables(0.0);
    dbg!(observables);

    Ok(())
}
