# SuperGross

SuperGross is a library for studying physical phenomena such as superfluidity
and supersolidity in cold-atom systems using the Gross-Pitaevskii equation. It
is designed for both computational performance and ease of use.

See [available functionality](#available-functionality) for a full list of what
SuperGross can do.

<p align="center">
  <img src="docs/figures/lattice.png" width="180" height="180" alt="Vortex lattice">
  <img src="docs/figures/droplet.png" width="180" height="180" alt="Vortex droplet">
  <img src="docs/figures/ring.png" width="180" height="180" alt="Supersolid ring">
</p>

<p align="center">
  <img src="docs/figures/sheets.png" width="180" height="180" alt="Vortex sheets">
  <img src="docs/figures/stacks.png" width="180" height="180" alt="Antidipolar disk stack">
  <img src="docs/figures/spiral.png" width="180" height="180" alt="Spiral interference fringes">
</p>

<p align="center">
  <img src="docs/figures/mushroom.png" width="180" height="180" alt="Rayleigh-Taylor mushroom">
  <img src="docs/figures/star.png" width="180" height="180" alt="Fivefold surface mode">
  <img src="docs/figures/melting.png" width="180" height="180" alt="Lattice melting">
</p>

<p align="center">
  <em>An assortment of physics of the super variety, courtesy of SuperGross.</em>
</p>

## Installation

SuperGross requires Rust 1.88 or later. To use it, run one of the following commands
in your project:

```sh
cargo add supergross                        # CPU only
cargo add supergross --features cuda        # CUDA GPU functionality
cargo add supergross --features plot        # Plotting and animation
cargo add supergross --features cuda,plot   # Both features
```

For best performance, in particular for simulations on the CPU, make sure to always
run your simulations in release mode with `cargo run --release`.

## Quick start

This example finds the ground state of a one-dimensional condensate in a
harmonic trap using a mean-field contact interaction:

```rust
use supergross::{
    Condensate1D1C, CondensateConfig1D1C, GroundStateMethod, closure,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
        grid_points_log2: 7, // 2^7 = 128 grid points
        length: 16.0,
        normalization: 1.0,
        mass: 1.0,
    })?;
    condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
    let g = 100.0;
    condensate.set_interaction_gp(closure!(move |n, _t| g * n));
    condensate.set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
    condensate.set_ground_state_method(GroundStateMethod::SplitStepFourier2Cpu {
        dt: 1.0e-2,
        max_iter: 1000,
        convergence: None,
    })?;
    condensate.ground_state()?;
    println!("{}", condensate.observables(0.0)?);
    Ok(())
}
```

This example runs a fixed number of imaginary-time steps and does not check for
convergence. See the [documentation](https://docs.rs/supergross) for more
information.

## Available functionality

Available functionality is listed below, with supported systems in italics.

- **Dimensions:** 1D, 2D, and 3D Cartesian grids.
- **Components:** Single-component condensates and binary mixtures with
  independently configurable masses, particle numbers, and trapping potentials.
- **Ground-state solvers (Gross-Pitaevskii):**
  - Second-order split-step Fourier method in imaginary time with optional
    residual-based convergence checks and adaptive time stepping on the CPU.
    (_all systems_)
  - Second-order split-step Fourier method in imaginary time with optional
    residual-based convergence checks and adaptive time stepping on the GPU.
    (_all systems_)
- **Real-time evolution (Gross-Pitaevskii):**
  - Second-order split-step Fourier method in real time on the CPU.
    (_all systems_)
  - Second-order split-step Fourier method in real time on the GPU.
    (_all systems_)
- **Initial states:** User-defined functions, superpositions of Gaussian modes,
  or previously saved order parameters. (_all systems_)
- **External trapping:** User-defined, time-dependent trapping potentials.
  (_all systems_)
- **Local interactions:** User-defined, time-dependent local interaction terms.
  (_all systems_)
- **Dipolar interactions:** Nonlocal dipole-dipole interactions with
  time-dependent coupling strength and polarization direction. (_3D1C_)
- **Moving frame:** Simulations in a reference frame with time-dependent
  velocity. (_1D_)
- **Rotating frame:** Simulations in a reference frame with time-dependent
  angular velocity and an arbitrary rotation axis in 3D. (_2D/3D_)
- **Ground-state momentum constraint:** Find ground states with a specified
  mean momentum. (_1D_)
- **Ground-state angular momentum constraint:** Find ground states with a
  specified mean angular momentum. Individual angular momentum components can
  be constrained independently in 3D. (_2D/3D_)
- **Observables:** Built-in computation of physical quantities relevant to the
  system under study, including energies, chemical potentials, and momenta.
  (_all systems_)
- **Monitoring:** Print simulation progress and observables, and record
  observables and order parameters at user-defined intervals. (_all systems_)
- **Plotting:** Plot densities, phases, and recorded observables.
  (_all systems_)
- **Video animation:** Built-in support for animating densities and phases.
  (_all systems_)

## CUDA requirements

CPU-only builds have no CUDA dependencies. To use the optional `cuda` feature,
make sure that you have a CUDA-capable GPU with a compatible CUDA toolkit
version installed (specifically, ensure NVRTC and cuFFT are available). The
version of [cudarc](https://crates.io/crates/cudarc) used when building
determines which CUDA toolkit versions are compatible.

## Features

CPU methods are available by default, and the optional `cuda` feature enables
GPU methods utilizing CUDA.

The `plot` feature enables plotting and video animation. To export MP4
animations, install FFmpeg with the `libx264` encoder and make sure the `ffmpeg`
executable is on your `PATH`.

## Further examples

- [1D1C mean-field system in a harmonic trap.](https://github.com/Caprissimo/supergross/blob/main/examples/mf_1d1c.rs)
  Run with
  `cargo run --release --example mf_1d1c`.
- [1D2C mean-field system in a harmonic trap.](https://github.com/Caprissimo/supergross/blob/main/examples/mf_1d2c.rs)
  Run with
  `cargo run --release --example mf_1d2c`.
- [2D1C mean-field system in a harmonic trap.](https://github.com/Caprissimo/supergross/blob/main/examples/mf_2d1c.rs)
  Run with
  `cargo run --release --example mf_2d1c`.
- [2D2C mean-field system in a harmonic trap.](https://github.com/Caprissimo/supergross/blob/main/examples/mf_2d2c.rs)
  Run with
  `cargo run --release --example mf_2d2c`.
- [3D1C mean-field system in a harmonic trap.](https://github.com/Caprissimo/supergross/blob/main/examples/mf_3d1c.rs)
  Run with
  `cargo run --release --example mf_3d1c`.
- [3D2C mean-field system in a harmonic trap.](https://github.com/Caprissimo/supergross/blob/main/examples/mf_3d2c.rs)
  Run with
  `cargo run --release --example mf_3d2c`.
- [1D2C LHY system with a momentum-constrained ground state and real-time evolution.](https://github.com/Caprissimo/supergross/blob/main/examples/lhy_1d2c.rs)
  Based on arXiv:2110.15675.
  Run with
  `cargo run --release --example lhy_1d2c --features plot`.
- [2D1C LHY droplet with a rotating ground state and real-time trap release.](https://github.com/Caprissimo/supergross/blob/main/examples/lhy_2d1c.rs)
  Based on arXiv:1905.09738.
  Run with
  `cargo run --release --example lhy_2d1c --features cuda,plot`.
- [3D1C dipolar LHY system in a toroidal trap.](https://github.com/Caprissimo/supergross/blob/main/examples/lhy_3d1c.rs)
  Based on arXiv:2003.06408.
  Run with
  `cargo run --release --example lhy_3d1c --features cuda,plot`.

## Acknowledgements

Acknowledgements are appreciated but not required.

## Warranty and numerical results

SuperGross is provided under GPL-3.0-or-later without warranty, to the extent
permitted by applicable law. The authors do not guarantee that numerical results
are correct and, to the extent permitted by applicable law, are not responsible
for consequences of relying on them. See
[LICENSE](https://github.com/Caprissimo/supergross/blob/main/LICENSE) for the
full terms.
