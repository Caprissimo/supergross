use proc_macro::TokenStream;
use quote::quote;
use syn::{BinOp, Expr, ExprClosure, Lit, Pat, UnOp, parse_macro_input};

#[proc_macro]
pub fn closure(input: TokenStream) -> TokenStream {
    let closure = parse_macro_input!(input as ExprClosure);
    expand(closure)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand(closure: ExprClosure) -> syn::Result<proc_macro2::TokenStream> {
    closure.modifiers.require_empty()?;
    if closure.asyncness.is_some()
        || closure.constness.is_some()
        || closure.capture.is_some()
        || closure.lifetimes.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err(syn::Error::new_spanned(
            &closure,
            "expected an unqualified closure with an expression body",
        ));
    }

    let mut arguments = Vec::new();
    for input in &closure.inputs {
        let Pat::Ident(input) = input else {
            return Err(syn::Error::new_spanned(
                input,
                "expected a plain argument name",
            ));
        };
        if input.by_ref.is_some()
            || input.mutability.is_some()
            || input.subpat.is_some()
        {
            return Err(syn::Error::new_spanned(
                input,
                "expected a plain argument name",
            ));
        }
        let name = input.ident.to_string();
        if name.starts_with("r#")
            || !name.is_ascii()
            || arguments.contains(&name)
        {
            return Err(syn::Error::new_spanned(
                input,
                "expected a unique ASCII argument name without a raw identifier",
            ));
        }
        arguments.push(name);
    }

    let expression = cuda_expression(&closure.body, &arguments)?;
    let inputs = closure.inputs.iter();
    let body = &closure.body;
    Ok(quote! {
        (|#(#inputs: f64),*| -> f64 { #body }, &[#(#arguments),*] as &[&str], #expression)
    })
}

fn cuda_expression(expr: &Expr, arguments: &[String]) -> syn::Result<String> {
    match expr {
        Expr::Lit(literal) => {
            if let Lit::Float(value) = &literal.lit {
                if value.suffix().is_empty() || value.suffix() == "f64" {
                    return Ok(value.base10_digits().to_owned());
                }
            }
        }
        Expr::Path(path) if path.qself.is_none() => {
            if let Some(ident) = path.path.get_ident() {
                let name = ident.to_string();
                if arguments.contains(&name) {
                    return Ok(name);
                }
            }
        }
        Expr::Paren(paren) => return cuda_expression(&paren.expr, arguments),
        Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
            return Ok(format!(
                "(-{})",
                cuda_expression(&unary.expr, arguments)?
            ));
        }
        Expr::Binary(binary) => {
            let op = match binary.op {
                BinOp::Add(_) => "+",
                BinOp::Sub(_) => "-",
                BinOp::Mul(_) => "*",
                BinOp::Div(_) => "/",
                _ => {
                    return Err(syn::Error::new_spanned(
                        expr,
                        "only +, -, *, and / are supported",
                    ));
                }
            };
            return Ok(format!(
                "({} {op} {})",
                cuda_expression(&binary.left, arguments)?,
                cuda_expression(&binary.right, arguments)?
            ));
        }
        _ => {}
    }
    Err(syn::Error::new_spanned(
        expr,
        "expected a floating-point literal, closure argument, arithmetic operation, or parenthesized expression",
    ))
}
