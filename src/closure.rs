#[doc(hidden)]
pub use supergross_macros::closure as __closure;

#[cfg(not(feature = "cuda"))]
#[macro_export]
macro_rules! closure {
    ($($input:tt)*) => {{
        let (cpu, _, _, _) = $crate::closure::__closure!($($input)*);
        cpu
    }};
}

#[cfg(feature = "cuda")]
#[macro_export]
macro_rules! closure {
    ($($input:tt)*) => {{
        let (cpu, arguments, body, captures) = $crate::closure::__closure!($($input)*);
        $crate::closure::Closure::new(cpu, arguments, body, &captures)
    }};
}

pub use crate::closure;

#[cfg(feature = "cuda")]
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

    pub fn cpu(&self) -> &F {
        &self.cpu
    }

    pub fn arguments(&self) -> &'static [&'static str] {
        self.arguments
    }

    pub fn cuda_body(&self) -> &str {
        &self.cuda_body
    }

    pub(crate) fn into_parts(self) -> (F, &'static [&'static str], String) {
        (self.cpu, self.arguments, self.cuda_body)
    }
}
