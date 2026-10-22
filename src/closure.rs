#[doc(hidden)]
pub use supergross_macros::closure as __closure;

#[cfg(not(feature = "cuda"))]
#[macro_export]
macro_rules! closure {
    ($($input:tt)*) => {{
        let (cpu, _, _) = $crate::closure::__closure!($($input)*);
        cpu
    }};
}

#[cfg(feature = "cuda")]
#[macro_export]
macro_rules! closure {
    ($($input:tt)*) => {{
        let (cpu, arguments, body) = $crate::closure::__closure!($($input)*);
        $crate::closure::Closure::new(cpu, arguments, body)
    }};
}

pub use crate::closure;

#[cfg(feature = "cuda")]
pub struct Closure<F> {
    cpu: F,
    arguments: &'static [&'static str],
    cuda_body: &'static str,
}

#[cfg(feature = "cuda")]
impl<F> Closure<F> {
    #[doc(hidden)]
    pub fn new(
        cpu: F,
        arguments: &'static [&'static str],
        cuda_body: &'static str,
    ) -> Self {
        Self {
            cpu,
            arguments,
            cuda_body,
        }
    }

    pub fn cpu(&self) -> &F {
        &self.cpu
    }

    pub fn arguments(&self) -> &'static [&'static str] {
        self.arguments
    }

    pub fn cuda_body(&self) -> &'static str {
        self.cuda_body
    }

    pub(crate) fn into_parts(
        self,
    ) -> (F, &'static [&'static str], &'static str) {
        (self.cpu, self.arguments, self.cuda_body)
    }
}
