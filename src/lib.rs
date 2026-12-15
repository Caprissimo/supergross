//! Fast numerical solvers for studying cold-atom systems.
//!
//! ## Choose your system
//!
//! - [1D1C --- One-dimensional, single-component system on a Cartesian grid](Condensate1D1C)
//! - [1D2C --- One-dimensional, two-component system on a Cartesian grid](Condensate1D2C)
//! - [2D1C --- Two-dimensional, single-component system on a Cartesian grid](Condensate2D1C)
//! - [2D2C --- Two-dimensional, two-component system on a Cartesian grid](Condensate2D2C)
//! - [3D1C --- Three-dimensional, single-component system on a Cartesian grid](Condensate3D1C)
//! - [3D2C --- Three-dimensional, two-component system on a Cartesian grid](Condensate3D2C)
//!
//! ## Quick start
//!
//! Find the ground state of an interacting one-dimensional condensate in a harmonic
//! trap, governed by the Gross-Pitaevskii equation:
//!
//! $$
//! \mu\psi(x) = \left[-\frac{1}{2}\partial_x^2 + \frac{x^2}{2} + 100|\psi(x)|^2\right]\psi(x),
//! \qquad \text{subject to} \qquad \int dx \\, |\psi(x)|^2= 1.
//! $$
//!
//! ```
//! use supergross::{
//!     Condensate1D1C, CondensateConfig1D1C, GroundStateMethod, closure,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
//!     grid_points_log2: 7, // 2^7 = 128 grid points
//!     length: 16.0,
//!     normalization: 1.0,
//!     mass: 1.0,
//! })?;
//! condensate.set_trap(closure!(|x, _t| 0.5 * x * x));
//! let g = 100.0;
//! condensate.set_interaction_gp(closure!(move |n, _t| g * n));
//! condensate.set_interaction_energy_density(closure!(move |n, _t| 0.5 * g * n * n));
//! condensate.set_ground_state_method(GroundStateMethod::SplitStepFourier2Cpu {
//!     dt: 1.0e-2,
//!     max_iter: 1000,
//!     convergence: None,
//! })?;
//! condensate.ground_state()?;
//! println!("{}", condensate.observables(0.0)?);
//! # Ok(())
//! # }
//! ```
//!
//! ## Features
//!
//! - `cuda` enables CUDA GPU functionality.
//! - `plot` enables plotting and animation. MP4 export requires `ffmpeg`
//!   executable on `PATH` with the `libx264` encoder.

#![warn(missing_docs)]

pub mod closure;
mod components;
mod condensate;
pub mod constants;
mod dipolar;
mod error;
mod evolve;
mod frame;
mod grid;
mod ground_state;
mod initialization;
mod io;
#[cfg(feature = "cuda")]
mod kernels;
mod monitor;
mod numerics;
mod observables;
mod operators;
#[cfg(feature = "plot")]
mod plot;
mod system;
mod validation;
mod workspace;

pub use components::ComponentId;
pub use condensate::{
    Condensate, CondensateConfig1D1C, CondensateConfig1D2C,
    CondensateConfig2D1C, CondensateConfig2D2C, CondensateConfig3D1C,
    CondensateConfig3D2C, Slice,
};
pub use error::SuperGrossError;
pub use evolve::EvolveMethod;
pub use ground_state::{
    AdaptiveResidualConvergence, ConstraintScalarConfig,
    ConstraintVector3Config, ConvergenceStatus, GroundStateMethod,
};
pub use initialization::InitializationBackend;
pub use monitor::{
    EvolveInfo, GroundStateInfo, MonitorConfig, MonitorInterval, Record,
};
pub use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
pub use num_complex::Complex;
pub use observables::{
    ComponentObservables1D, ComponentObservables2D, ComponentObservables3D,
    Observables, Observables1D1C, Observables1D2C, Observables2D1C,
    Observables2D2C, Observables3D1C, Observables3D2C, ObservablesBackend,
};
#[cfg(feature = "plot")]
pub use plot::AxisScale;
pub use system::{
    System1D1C, System1D2C, System2D1C, System2D2C, System3D1C, System3D2C,
};

/// A one-dimensional, single-component condensate on a Cartesian grid.
///
/// Its order parameter obeys the Gross-Pitaevskii equation (with $\hbar = 1$):
///
/// $$
/// i\partial_t\psi(x,t) = \left[-\frac{1}{2m}\partial_x^2 + V_{\mathrm{trap}}(x,t) + V_{\mathrm{int}}(n,t) - v(t)(-i\partial_x)\right]\psi(x,t).
/// $$
///
/// Here $m$ is the mass, $n = |\psi(x,t)|^2$, $V_{\mathrm{trap}}(x,t)$ the trap set by
/// [`set_trap()`](#method.set_trap), and $V_{\mathrm{int}}(n,t)$ the local
/// interaction potential set by [`set_interaction_gp()`](#method.set_interaction_gp).
/// The potentials default to zero. The optional velocity $v(t)$ is set by
/// [`set_moving_frame()`](#method.set_moving_frame), defaulting to zero.
///
/// Initialize the condensate with [`CondensateConfig1D1C`].
/// See [`Observables1D1C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate1D1C = Condensate<System1D1C>;

/// A one-dimensional, two-component condensate on a Cartesian grid.
///
/// Its order parameters obey the Gross-Pitaevskii equations (with $\hbar = 1$):
///
/// $$
/// i\partial_t\psi\_j(x,t) = \left[-\frac{1}{2m\_j}\partial_x^2 + V\_{\mathrm{trap},j}(x,t) + V\_{\mathrm{int},j}(n\_1,n\_2,t) - v(t)(-i\partial_x)\right]\psi\_j(x,t), \qquad j=1,2.
/// $$
///
/// Here $m_j$ is the mass of component $j$, $n_j = |\psi_j(x,t)|^2$,
/// $V_{\mathrm{trap},j}(x,t)$ the trap set for that component by
/// [`set_trap()`](#method.set_trap), and $V_{\mathrm{int},j}(n_1,n_2,t)$ the
/// local interaction potentials set by
/// [`set_interaction_gp()`](#method.set_interaction_gp). The potentials default
/// to zero. The optional velocity $v(t)$ is set by
/// [`set_moving_frame()`](#method.set_moving_frame), defaulting to zero.
///
/// Initialize the condensate with [`CondensateConfig1D2C`].
/// See [`Observables1D2C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate1D2C = Condensate<System1D2C>;

/// A two-dimensional, single-component condensate on a Cartesian grid.
///
/// Its order parameter obeys the Gross-Pitaevskii equation (with $\hbar = 1$):
///
/// $$
/// i\partial_t\psi(\mathbf{r},t) = \left[-\frac{1}{2m}\nabla^2 + V_{\mathrm{trap}}(\mathbf{r},t) + V_{\mathrm{int}}(n,t) - \Omega(t)L_z\right]\psi(\mathbf{r},t).
/// $$
///
/// Here $\mathbf{r} = (x,y)$, $\nabla^2 = \partial_x^2 + \partial_y^2$,
/// $m$ the mass, $n = |\psi(\mathbf{r},t)|^2$,
/// $V_{\mathrm{trap}}(\mathbf{r},t)$ the trap set by [`set_trap()`](#method.set_trap),
/// and $V_{\mathrm{int}}(n,t)$ the local interaction potential set by
/// [`set_interaction_gp()`](#method.set_interaction_gp). The potentials default to zero.
/// The angular momentum operator $L_z$ is $-i(x\partial_y - y\partial_x)$,
/// and the optional angular velocity $\Omega(t)$ is set by
/// [`set_rotating_frame()`](#method.set_rotating_frame), defaulting to zero.
///
/// Initialize the condensate with [`CondensateConfig2D1C`].
/// See [`Observables2D1C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate2D1C = Condensate<System2D1C>;

/// A two-dimensional, two-component condensate on a Cartesian grid.
///
/// Its order parameters obey the Gross-Pitaevskii equations (with $\hbar = 1$):
///
/// $$
/// i\partial_t\psi\_j(\mathbf{r},t) = \left[-\frac{1}{2m\_j}\nabla^2 + V\_{\mathrm{trap},j}(\mathbf{r},t) + V\_{\mathrm{int},j}(n\_1,n\_2,t) - \Omega(t)L_z\right]\psi\_j(\mathbf{r},t), \qquad j=1,2.
/// $$
///
/// Here $\mathbf{r} = (x,y)$, $\nabla^2 = \partial_x^2 + \partial_y^2$,
/// $m_j$ is the mass of component $j$, $n_j = |\psi_j(\mathbf{r},t)|^2$,
/// $V_{\mathrm{trap},j}(\mathbf{r},t)$ the trap set for that component by
/// [`set_trap()`](#method.set_trap), and $V_{\mathrm{int},j}(n_1,n_2,t)$ the
/// local interaction potentials set by
/// [`set_interaction_gp()`](#method.set_interaction_gp). The potentials default
/// to zero. The angular momentum operator $L_z$ is $-i(x\partial_y - y\partial_x)$,
/// and the optional angular velocity $\Omega(t)$ is set by
/// [`set_rotating_frame()`](#method.set_rotating_frame), defaulting to zero.
///
/// Initialize the condensate with [`CondensateConfig2D2C`].
/// See [`Observables2D2C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate2D2C = Condensate<System2D2C>;

/// A three-dimensional, single-component condensate on a Cartesian grid.
///
/// Its order parameter obeys the Gross-Pitaevskii equation (with $\hbar = 1$):
///
/// $$
/// i\partial_t\psi(\mathbf{r},t) = \left[-\frac{1}{2m}\nabla^2 + V_{\mathrm{trap}}(\mathbf{r},t) + V_{\mathrm{int}}(n,t) + V_{\mathrm{dd}}(\mathbf{r},t) - \boldsymbol{\Omega}(t)\cdot\mathbf{L}\right]\psi(\mathbf{r},t).
/// $$
///
/// Here $\mathbf{r} = (x,y,z)$, $\nabla^2 = \partial_x^2 + \partial_y^2 + \partial_z^2$,
/// $m$ the mass, $n = |\psi(\mathbf{r},t)|^2$,
/// $V_{\mathrm{trap}}(\mathbf{r},t)$ the trap set by [`set_trap()`](#method.set_trap),
/// and $V_{\mathrm{int}}(n,t)$ the local interaction potential set by
/// [`set_interaction_gp()`](#method.set_interaction_gp). The potentials default to zero.
/// The angular momentum operator $\mathbf{L}$ is $-i\mathbf{r}\times\nabla$,
/// and the optional angular velocity $\boldsymbol{\Omega}(t)$ is set by
/// [`set_rotating_frame()`](#method.set_rotating_frame), defaulting to zero.
/// The optional dipolar potential $V_{\mathrm{dd}}$ (defaulting to zero) is set by
/// [`set_interaction_dipolar()`](#method.set_interaction_dipolar) and is given by
///
/// $$
/// V\_{\mathrm{dd}}(\mathbf{r},t) = \int d\mathbf{r}^{\prime}\\,U\_{\mathrm{dd}}(\mathbf{r}-\mathbf{r}^{\prime},t)n(\mathbf{r}^{\prime},t),
/// $$
///
/// $$
/// U\_{\mathrm{dd}}(\mathbf{r},t) = \frac{3g\_{\mathrm{dd}}(t)}{4\pi|\mathbf{r}|^3}\left[1-3\frac{(\mathbf{e}(t)\cdot\mathbf{r})^2}{|\mathbf{r}|^2}\right],
/// $$
///
/// Here $g_{\mathrm{dd}}(t)$ is the dipolar coupling strength and $\mathbf{e}(t)$
/// is the unit dipole direction.
///
/// Initialize the condensate with [`CondensateConfig3D1C`].
/// See [`Observables3D1C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate3D1C = Condensate<System3D1C>;

/// A three-dimensional, two-component condensate on a Cartesian grid.
///
/// Its order parameters obey the Gross-Pitaevskii equations (with $\hbar = 1$):
///
/// $$
/// i\partial_t\psi\_j(\mathbf{r},t) = \left[-\frac{1}{2m\_j}\nabla^2 + V\_{\mathrm{trap},j}(\mathbf{r},t) + V\_{\mathrm{int},j}(n\_1,n\_2,t) - \boldsymbol{\Omega}(t)\cdot\mathbf{L}\right]\psi\_j(\mathbf{r},t), \qquad j=1,2.
/// $$
///
/// Here $\mathbf{r} = (x,y,z)$, $\nabla^2 = \partial_x^2 + \partial_y^2 + \partial_z^2$,
/// $m_j$ is the mass of component $j$, $n_j = |\psi_j(\mathbf{r},t)|^2$,
/// $V_{\mathrm{trap},j}(\mathbf{r},t)$ the trap set for that component by
/// [`set_trap()`](#method.set_trap), and $V_{\mathrm{int},j}(n_1,n_2,t)$ the
/// local interaction potentials set by
/// [`set_interaction_gp()`](#method.set_interaction_gp). The potentials default
/// to zero. The angular momentum operator $\mathbf{L}$ is $-i\mathbf{r}\times\nabla$,
/// and the optional angular velocity $\boldsymbol{\Omega}(t)$ is set by
/// [`set_rotating_frame()`](#method.set_rotating_frame), defaulting to zero.
///
/// Initialize the condensate with [`CondensateConfig3D2C`].
/// See [`Observables3D2C`] for the quantities returned by [`observables()`](#method.observables).
pub type Condensate3D2C = Condensate<System3D2C>;
