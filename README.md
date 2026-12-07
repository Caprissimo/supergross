# SuperGross

SuperGross is a library for studying physical phenomena such as superfluidity or
supersolidity in cold-atom systems with the Gross–Pitaevskii equation. It
currently has functionality for computing ground states as well as real-time
evolution for one- and two-component condensates in one, two, and three
dimensions.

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

## Methods

CPU methods are available by default, and the optional `cuda` feature enables
GPU methods utilizing CUDA.

The `plot` feature enables plotting and video animation. To export MP4
animations, install FFmpeg with the `libx264` encoder and make sure the `ffmpeg`
executable is on your `PATH`.

## Further examples

- [1D single-component ground state](https://github.com/Caprissimo/supergross/blob/main/examples/mf_1d1c.rs) TODO: describe
  Run with
  `cargo run --release --example mf_1d1c`.

## Acknowledgements

Acknowledgements are appreciated but not required.

## Warranty and numerical results

SuperGross is provided under GPL-3.0-or-later without warranty, to the extent
permitted by applicable law. The authors do not guarantee that numerical results
are correct and, to the extent permitted by applicable law, are not responsible
for consequences of relying on them. See
[LICENSE](https://github.com/Caprissimo/supergross/blob/main/LICENSE) for the
full terms.
