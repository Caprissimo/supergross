//! With the `cuda` feature, use [`closure!`](crate::closure!) for `set_trap`,
//! `set_interaction_gp`, `set_interaction_energy_density`, and `initialize_psi`.
//! Without the `cuda` feature, these methods accept ordinary Rust closures.

#[doc(hidden)]
pub use supergross_macros::closure as __closure;

#[cfg(not(feature = "cuda"))]
#[macro_export]
#[doc = include_str!("closure.md")]
macro_rules! closure {
    ($($input:tt)*) => {{
        let (cpu, _, _, _) = $crate::closure::__closure!($($input)*);
        cpu
    }};
}

#[cfg(feature = "cuda")]
#[macro_export]
#[doc = include_str!("closure.md")]
macro_rules! closure {
    ($($input:tt)*) => {{
        let (cpu, arguments, body, captures) = $crate::closure::__closure!($($input)*);
        $crate::closure::Closure::new(cpu, arguments, body, &captures)
    }};
}

pub use crate::closure;

#[cfg(feature = "cuda")]
/// A Rust closure and its CUDA expression, produced by [`closure!`](crate::closure!).
#[derive(Clone)]
pub struct Closure<F> {
    cpu: F,
    arguments: &'static [&'static str],
    cuda_body: String,
}

#[cfg(feature = "cuda")]
impl<F> Closure<F> {
    #[doc(hidden)]
    pub fn new(
        cpu: F,
        arguments: &'static [&'static str],
        cuda_body: &'static str,
        captures: &[f64],
    ) -> Self {
        let mut cuda_body = cuda_body.to_owned();
        for (index, value) in captures.iter().enumerate() {
            let value = format!(
                "(__longlong_as_double(0x{:016x}ULL))",
                value.to_bits()
            );
            cuda_body =
                cuda_body.replace(&format!("@sg_capture_{index}@"), &value);
        }
        Self {
            cpu,
            arguments,
            cuda_body,
        }
    }

    /// Returns the Rust closure.
    pub fn cpu(&self) -> &F {
        &self.cpu
    }

    /// Returns the closure argument names for the CUDA expression.
    pub fn arguments(&self) -> &'static [&'static str] {
        self.arguments
    }

    /// Returns the generated CUDA function body.
    pub fn cuda_body(&self) -> &str {
        &self.cuda_body
    }

    pub(crate) fn into_parts(self) -> (F, &'static [&'static str], String) {
        (self.cpu, self.arguments, self.cuda_body)
    }
}
