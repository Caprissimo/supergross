use proc_macro::TokenStream;
use quote::quote;
use syn::{BinOp, Expr, ExprClosure, Lit, Pat, Stmt, UnOp, parse_macro_input};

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
            "expected an unqualified closure without an explicit return type",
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

    let bindings = arguments
        .iter()
        .map(|name| (name.clone(), name.clone()))
        .collect();
    let cuda_body = cuda_body(&closure.body, bindings)?;
    let inputs = closure.inputs.iter();
    let body = match &*closure.body {
        Expr::Block(block) => quote!(#block),
        expression => quote!({ #expression }),
    };
    Ok(quote! {
        (|#(#inputs: f64),*| -> f64 #body, &[#(#arguments),*] as &[&str], #cuda_body)
    })
}

fn cuda_body(
    expr: &Expr,
    mut bindings: Vec<(String, String)>,
) -> syn::Result<String> {
    let Expr::Block(block) = expr else {
        return Ok(format!("return {};", cuda_expression(expr, &bindings)?));
    };
    if block.label.is_some() || !block.attrs.is_empty() {
        return Err(syn::Error::new_spanned(block, "expected a plain block"));
    }
    let Some((Stmt::Expr(result, None), statements)) =
        block.block.stmts.split_last()
    else {
        return Err(syn::Error::new_spanned(
            block,
            "expected a final expression without a semicolon",
        ));
    };
    let mut source = String::new();
    for statement in statements {
        let Stmt::Local(local) = statement else {
            return Err(syn::Error::new_spanned(
                statement,
                "only let bindings are supported before the final expression",
            ));
        };
        local.modifiers.require_empty()?;
        let Pat::Ident(ident) = &local.pat else {
            return Err(syn::Error::new_spanned(
                &local.pat,
                "expected a plain local variable name",
            ));
        };
        if !local.attrs.is_empty()
            || !ident.attrs.is_empty()
            || ident.by_ref.is_some()
            || ident.mutability.is_some()
            || ident.subpat.is_some()
        {
            return Err(syn::Error::new_spanned(
                local,
                "expected an immutable let binding without attributes",
            ));
        }
        let Some(init) = &local.init else {
            return Err(syn::Error::new_spanned(
                local,
                "let bindings require an initializer",
            ));
        };
        if init.diverge.is_some() {
            return Err(syn::Error::new_spanned(
                local,
                "let-else is not supported",
            ));
        }
        let value = cuda_expression(&init.expr, &bindings)?;
        let mut name = format!("sg_local_{}", bindings.len());
        while bindings.iter().any(|(_, existing)| existing == &name) {
            name.push('_');
        }
        source.push_str(&format!("const double {name} = {value};\n"));
        bindings.push((ident.ident.to_string(), name));
    }
    source
        .push_str(&format!("return {};", cuda_expression(result, &bindings)?));
    Ok(source)
}

fn cuda_expression(
    expr: &Expr,
    bindings: &[(String, String)],
) -> syn::Result<String> {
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
                if let Some((_, cuda_name)) = bindings
                    .iter()
                    .rev()
                    .find(|(rust_name, _)| rust_name == &name)
                {
                    return Ok(cuda_name.clone());
                }
            }
        }
        Expr::Paren(paren) => return cuda_expression(&paren.expr, bindings),
        Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
            return Ok(format!(
                "(-{})",
                cuda_expression(&unary.expr, bindings)?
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
                cuda_expression(&binary.left, bindings)?,
                cuda_expression(&binary.right, bindings)?
            ));
        }
        _ => {}
    }
    Err(syn::Error::new_spanned(
        expr,
        "expected a floating-point literal, argument or local variable, arithmetic operation, or parenthesized expression",
    ))
}
