#![cfg(feature = "cuda")]

use std::error::Error;

use approx::assert_relative_eq;
use cudarc::cufft::sys::double2;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use supergross::Complex;
use supergross::closure::{Closure, closure};

const INPUTS: [f64; 16] = [
    -4.0, 10.0, -420.0, 6.9, 1917.0, 0.3333, 1.5e30, -0.5, 0.0, 0.5, 1.0, 1.5,
    7.11, 33.334, 1.1111, 9.99e101,
];

fn assert_cpu_gpu_match<F, R, const N: usize>(
    closure: Closure<F>,
    inputs: &[[f64; N]],
    evaluate_cpu: impl Fn(&F, [f64; N]) -> R,
) -> Result<(), Box<dyn Error>>
where
    R: Into<Complex<f64>>,
{
    let rows = u32::try_from(inputs.len())?;
    let parameters = closure
        .arguments()
        .iter()
        .map(|name| format!("double {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    let arguments = (0..N)
        .map(|column| format!("row[{column}]"))
        .collect::<Vec<_>>()
        .join(", ");
    let body = closure.cuda_body();
    let source = format!(
        r#"
__device__ auto evaluate({parameters}) {{ {body} }}

__device__ double2 into_complex(double value) {{
    return make_double2(value, 0.0);
}}

__device__ double2 into_complex(double2 value) {{
    return value;
}}

extern "C" __global__ void evaluate_rows(
    const double* inputs, double2* outputs, unsigned int rows
) {{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows) {{
        const double* row = inputs + idx * {N};
        outputs[idx] = into_complex(evaluate({arguments}));
    }}
}}
"#
    );

    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let module = context.load_module(compile_ptx(source)?)?;
    let kernel = module.load_function("evaluate_rows")?;
    let device_inputs = stream.clone_htod(inputs.as_flattened())?;
    let mut device_outputs = unsafe { stream.alloc::<double2>(inputs.len())? };
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&device_inputs)
            .arg(&mut device_outputs)
            .arg(&rows)
            .launch(LaunchConfig::for_num_elems(rows))?;
    }
    let outputs = stream.clone_dtoh(&device_outputs)?;
    for (input, actual) in inputs.iter().zip(outputs) {
        let expected = evaluate_cpu(closure.cpu(), *input).into();
        assert_relative_eq!(
            actual.x,
            expected.re,
            epsilon = 1.0e-12,
            max_relative = 1.0e-12
        );
        assert_relative_eq!(
            actual.y,
            expected.im,
            epsilon = 1.0e-12,
            max_relative = 1.0e-12
        );
    }

    Ok(())
}

#[test]
fn identity() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(closure!(|x| x), INPUTS.as_chunks().0, |f, [x]| f(x))
}

#[test]
fn arithmetic() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| (2.0 * x + 3.0) / (x - 4.0)),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn tuple_arguments() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|(x, y), t| x - 2.0 * y + 3.0 * t),
        INPUTS.as_chunks().0,
        |f, [x, y, t]| f((x, y), t),
    )
}

#[test]
fn move_capture_and_locals() -> Result<(), Box<dyn Error>> {
    let g = 0.3;
    assert_cpu_gpu_match(
        closure!(move |x| {
            let y = x + g;
            let y = -y;
            y * g
        }),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn mutable_locals_and_assignment() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| {
            let mut y = 1.0;
            y = x + 0.5 * y;
            let mut y = y - x * x;
            y = -y;
            y + x
        }),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
#[expect(
    clippy::assign_op_pattern,
    reason = "closure! does not support compound assignment"
)]
fn conditional_statements() -> Result<(), Box<dyn Error>> {
    let threshold = 2.0;
    assert_cpu_gpu_match(
        closure!(move |x| {
            let mut y = x;
            if x < 0.0 {
                let x = -x;
                y = x;
                if x > threshold {
                    y = y + 1.0;
                }
            } else if x == 0.0 {
                y = threshold;
            } else {
                let x = x * x;
                y = y + x + 1.0;
            }

            y + x
        }),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "Explicitly testing logical negation in closure!"
)]
fn logical_operators_in_conditions() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| {
            let mut y = 0.0;
            if !(x < 0.0) && (x < 1.0 || x > 2.0) {
                y = 1.0;
            }
            y
        }),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
#[expect(
    clippy::assign_op_pattern,
    reason = "closure! does not support compound assignment"
)]
fn fixed_range_for_loops() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| {
            let mut acc = 0.0;
            for _ in -2..2 {
                let increment = x + 0.5;
                for _ in 1..3 {
                    acc = acc + increment
                }
            }

            acc
        }),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn loop_counter_cast() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| {
            let mut acc = 0.0;
            for i in -2..2 {
                acc = acc + x + i as f64;
            }

            acc
        }),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn complex_output() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|(x, y)| Complex::new(x - 2.0 * y, x + 2.0 * y)),
        INPUTS.as_chunks().0,
        |f, [x, y]| f((x, y)),
    )
}

#[test]
fn minimum_and_maximum() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|(x, y)| Complex::new(x.min(y), x.max(y))),
        INPUTS.as_chunks().0,
        |f, [x, y]| f((x, y)),
    )
}

#[test]
fn exponential_logarithm_and_absolute_value() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| Complex::new(x.exp(), (x.abs() + 1.0).ln())),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn square_root_and_power() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| Complex::new(
            (x.abs() + 5.0).sqrt(),
            (x.abs() + 5.0).powf(1.5)
        )),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn sine_and_cosine() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|x| Complex::new(x.sin(), x.cos())),
        INPUTS.as_chunks().0,
        |f, [x]| f(x),
    )
}

#[test]
fn hyperbolic_tangent_and_arctangent() -> Result<(), Box<dyn Error>> {
    assert_cpu_gpu_match(
        closure!(|(x, y)| Complex::new(x.tanh(), y.atan2(x))),
        INPUTS.as_chunks().0,
        |f, [x, y]| f((x, y)),
    )
}
