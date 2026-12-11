Used to transform a Rust closure into functions that can be used by both CPU and
CUDA GPU implementations.

When the `cuda` feature is enabled, setters for traps, local interactions, and
order parameter initialization need a CUDA expression as well as a Rust closure,
and the `closure!` macro produces both. Without the `cuda` feature, it returns
an ordinary Rust closure, and using `closure!` thus lets the same source compile
with either feature configuration.

The macro accepts a restricted closure expression. Arguments are `f64` values or
tuples of `f64` values. The body can use floating-point literals, `f64`
captures, `+`, `-`, `*`, `/`, `sin`, `cos`, `tanh`, `atan2`, `exp`, `ln`,
`sqrt`, `abs`, `powf`, `min`, `max`, `let` bindings, assignments, and
`Complex::new` for complex results. Captured values used by the expression must
be `f64`. Local bindings require an initializer. Use `let mut name = value;` to
declare a mutable local and `name = expression;` to update it. Use `if`, `else
if`, and `else` as statements before the block's final expression. Conditions
can compare `f64` values with `==`, `!=`, `<`, `<=`, `>`, and `>=`. Use `&&`,
`||`, and `!` with Boolean expressions. Both `&&` and `||` short-circuit on the
CPU and with CUDA. Each branch can declare its own locals and update mutable
locals from an enclosing block. Use a half-open range such as `0..3` for a
fixed-count `for` loop. Both bounds must be unsuffixed integer literals in the
`i32` range. Use an `f64` cast `i as f64` to read a named counter `i`, or use
`_` for an unused counter. The loop body can declare locals and update mutable
locals from the enclosing block. These syntax restrictions also apply without
`cuda`.

When using CUDA, closure argument names become parameter names in generated CUDA
code. Avoid keywords such as `class`, `template`, and `typename`, and names that
conflict with CUDA functions used in the expression.

# Example

Set the local interaction term in the Gross-Pitaevskii equation for a
one-component system.

```no_run
use supergross::closure;
# use supergross::{Condensate1D1C, CondensateConfig1D1C};
# fn main() -> Result<(), supergross::SuperGrossError> {
# let mut condensate = Condensate1D1C::new(CondensateConfig1D1C {
#     grid_points_log2: 6,
#     length: 10.0,
#     normalization: 1.0,
#     mass: 1.0,
# })?;
let g = 1.0;
condensate.set_interaction_gp(closure!(move |n, _t| g * n));
# Ok(())
# }
```
