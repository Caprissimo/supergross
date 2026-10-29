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
        || closure.lifetimes.is_some()
        || !matches!(closure.output, syn::ReturnType::Default)
    {
        return Err(syn::Error::new_spanned(
            &closure,
            "expected an unqualified closure without an explicit return type",
        ));
    }

    let mut arguments = Vec::new();
    let mut types = Vec::new();
    for input in &closure.inputs {
        types.push(argument_type(input, &mut arguments)?);
    }

    let bindings = arguments
        .iter()
        .map(|name| (name.clone(), name.clone()))
        .collect();
    let mut captures = Vec::new();
    let cuda_body = cuda_body(&closure.body, bindings, &mut captures)?;
    let capture = &closure.capture;
    let capture_count = captures.len();
    let values =
        proc_macro2::Ident::new("sg_captures", proc_macro2::Span::mixed_site());
    let inputs = closure.inputs.iter();
    let body = match &*closure.body {
        Expr::Block(block) => quote!(#block),
        expression => quote!({ #expression }),
    };
    Ok(quote! {
        {
            let #values: [f64; #capture_count] = [#(#captures),*];
            (#capture |#(#inputs: #types),*| #body,
             &[#(#arguments),*] as &[&str], #cuda_body, #values)
        }
    })
}

fn argument_type(
    input: &Pat,
    arguments: &mut Vec<String>,
) -> syn::Result<proc_macro2::TokenStream> {
    if let Pat::Tuple(tuple) = input {
        let types = tuple
            .elems
            .iter()
            .map(|element| argument_type(element, arguments))
            .collect::<syn::Result<Vec<_>>>()?;
        return Ok(quote!((#(#types,)*)));
    }
    let Pat::Ident(input) = input else {
        return Err(syn::Error::new_spanned(
            input,
            "expected a plain argument name or tuple pattern",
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
    if name.starts_with("r#") || !name.is_ascii() || arguments.contains(&name) {
        return Err(syn::Error::new_spanned(
            input,
            "expected a unique ASCII argument name without a raw identifier",
        ));
    }
    arguments.push(name);
    Ok(quote!(f64))
}

fn cuda_body(
    expr: &Expr,
    mut bindings: Vec<(String, String)>,
    captures: &mut Vec<syn::Ident>,
) -> syn::Result<String> {
    let Expr::Block(block) = expr else {
        return Ok(format!(
            "return {};",
            cuda_expression(expr, &bindings, captures)?
        ));
    };
    if block.label.is_some() || !block.attrs.is_empty() {
        return Err(syn::Error::new_spanned(block, "expected a plain block"));
    }
    let Some((Stmt::Expr(result, None), statements)) =
        block.block.stmts.split_last()
    else {
        return Err(syn::Error::new_spanned(
            block,
            "expected a final expression without 'return'",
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
        let value = cuda_expression(&init.expr, &bindings, captures)?;
        let mut name = format!("sg_local_{}", bindings.len());
        while bindings.iter().any(|(_, existing)| existing == &name) {
            name.push('_');
        }
        source.push_str(&format!("const auto {name} = {value};\n"));
        bindings.push((ident.ident.to_string(), name));
    }
    source.push_str(&format!(
        "return {};",
        cuda_expression(result, &bindings, captures)?
    ));
    Ok(source)
}

fn cuda_expression(
    expr: &Expr,
    bindings: &[(String, String)],
    captures: &mut Vec<syn::Ident>,
) -> syn::Result<String> {
    match expr {
        Expr::Return(_) => {
            return Err(syn::Error::new_spanned(
                expr,
                "explicit 'return' is not supported",
            ));
        }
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
                let index = match captures
                    .iter()
                    .position(|capture| capture == ident)
                {
                    Some(index) => index,
                    None => {
                        captures.push(ident.clone());
                        captures.len() - 1
                    }
                };
                return Ok(format!("@sg_capture_{index}@"));
            }
        }
        Expr::Paren(paren) => {
            return cuda_expression(&paren.expr, bindings, captures);
        }
        Expr::Call(call) => {
            if let Expr::Path(path) = &*call.func {
                if path.qself.is_none()
                    && path.path.segments.len() == 2
                    && path.path.segments[0].ident == "Complex"
                    && path.path.segments[1].ident == "new"
                    && path
                        .path
                        .segments
                        .iter()
                        .all(|segment| segment.arguments.is_empty())
                    && call.args.len() == 2
                {
                    return Ok(format!(
                        "make_double2({}, {})",
                        cuda_expression(&call.args[0], bindings, captures)?,
                        cuda_expression(&call.args[1], bindings, captures)?,
                    ));
                }
            }
        }
        Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
            return Ok(format!(
                "(-{})",
                cuda_expression(&unary.expr, bindings, captures)?
            ));
        }
        Expr::MethodCall(call) => {
            let (function, argument_count) = match call
                .method
                .to_string()
                .as_str()
            {
                "sin" => ("sin", 0),
                "cos" => ("cos", 0),
                "exp" => ("exp", 0),
                "ln" => ("log", 0),
                "sqrt" => ("sqrt", 0),
                "abs" => ("fabs", 0),
                "powf" => ("pow", 1),
                _ => {
                    return Err(syn::Error::new_spanned(
                        &call.method,
                        "only sin, cos, exp, ln, sqrt, abs, and powf are supported",
                    ));
                }
            };
            if call.turbofish.is_some() || call.args.len() != argument_count {
                return Err(syn::Error::new_spanned(
                    call,
                    format!(
                        "expected {argument_count} arguments without generic arguments"
                    ),
                ));
            }
            let mut arguments =
                vec![cuda_expression(&call.receiver, bindings, captures)?];
            for argument in &call.args {
                arguments.push(cuda_expression(argument, bindings, captures)?);
            }
            return Ok(format!("{function}({})", arguments.join(", ")));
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
                cuda_expression(&binary.left, bindings, captures)?,
                cuda_expression(&binary.right, bindings, captures)?
            ));
        }
        _ => {}
    }
    Err(syn::Error::new_spanned(
        expr,
        "expected an expression evaluating to f64 or Complex<f64>; supported expressions are floating-point literals, f64 captures, local variables, scalar arithmetic, supported mathematical method calls, Complex::new(re, im) with f64 components, and parenthesized expressions",
    ))
}
