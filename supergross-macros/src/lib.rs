use proc_macro::TokenStream;
use quote::quote;
use syn::{
    BinOp, Block, Expr, ExprClosure, ExprForLoop, ExprIf, Lit, Pat,
    RangeLimits, Stmt, Type, UnOp, parse_macro_input,
};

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
        .map(|name| Binding {
            rust_name: name.clone(),
            cuda_name: name.clone(),
            kind: BindingKind::Immutable,
        })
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

struct Binding {
    rust_name: String,
    cuda_name: String,
    kind: BindingKind,
}

#[derive(PartialEq, Eq)]
enum BindingKind {
    Immutable,
    Mutable,
    LoopCounter,
}

fn find_binding<'a>(
    bindings: &'a [Binding],
    name: &str,
) -> Option<&'a Binding> {
    bindings
        .iter()
        .rev()
        .find(|binding| binding.rust_name == name)
}

fn cuda_local_name(bindings: &[Binding]) -> String {
    let mut name = format!("sg_local_{}", bindings.len());
    while bindings.iter().any(|binding| binding.cuda_name == name) {
        name.push('_');
    }

    name
}

fn cuda_body(
    expr: &Expr,
    mut bindings: Vec<Binding>,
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
    cuda_statements(statements, &mut bindings, captures, &mut source)?;
    source.push_str(&format!(
        "return {};",
        cuda_expression(result, &bindings, captures)?
    ));

    Ok(source)
}

fn cuda_statements(
    statements: &[Stmt],
    bindings: &mut Vec<Binding>,
    captures: &mut Vec<syn::Ident>,
    source: &mut String,
) -> syn::Result<()> {
    for statement in statements {
        if let Stmt::Expr(Expr::If(branch), _) = statement {
            cuda_if(branch, bindings, captures, source)?;
            source.push('\n');
            continue;
        }
        if let Stmt::Expr(Expr::ForLoop(loop_expr), _) = statement {
            cuda_for(loop_expr, bindings, captures, source)?;
            source.push('\n');
            continue;
        }
        if let Stmt::Expr(Expr::Assign(assign), _) = statement
            && assign.attrs.is_empty()
        {
            let target = &*assign.left;
            let binding = match target {
                Expr::Path(path) if path.qself.is_none() => {
                    path.path.get_ident().and_then(|ident| {
                        find_binding(bindings, &ident.to_string())
                    })
                }
                _ => None,
            };
            let Some(binding) =
                binding.filter(|binding| binding.kind == BindingKind::Mutable)
            else {
                return Err(syn::Error::new_spanned(
                    target,
                    "assignment requires a mutable local variable",
                ));
            };
            let value = cuda_expression(&assign.right, bindings, captures)?;
            source.push_str(&format!("{} = {value};\n", binding.cuda_name));
            continue;
        }
        let Stmt::Local(local) = statement else {
            return Err(syn::Error::new_spanned(
                statement,
                "expected a let binding, plain assignment, if statement, or for loop",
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
            || ident.subpat.is_some()
        {
            return Err(syn::Error::new_spanned(
                local,
                "expected a plain let binding without attributes",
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
        let value = cuda_expression(&init.expr, bindings, captures)?;
        let name = cuda_local_name(bindings);
        let (kind, qualifier) = if ident.mutability.is_some() {
            (BindingKind::Mutable, "")
        } else {
            (BindingKind::Immutable, "const ")
        };
        source.push_str(&format!("{qualifier}auto {name} = {value};\n"));
        bindings.push(Binding {
            rust_name: ident.ident.to_string(),
            cuda_name: name,
            kind,
        });
    }

    Ok(())
}

fn cuda_if(
    branch: &ExprIf,
    bindings: &mut Vec<Binding>,
    captures: &mut Vec<syn::Ident>,
    source: &mut String,
) -> syn::Result<()> {
    if !branch.attrs.is_empty() {
        return Err(syn::Error::new_spanned(
            branch,
            "expected an if statement without attributes",
        ));
    }
    let condition = cuda_expression(&branch.cond, bindings, captures)?;
    source.push_str(&format!("if ({condition}) "));
    cuda_block(&branch.then_branch, bindings, captures, source)?;
    if let Some((_, alternative)) = &branch.else_branch {
        source.push_str(" else ");
        match &**alternative {
            Expr::If(branch) => cuda_if(branch, bindings, captures, source)?,
            Expr::Block(block)
                if block.attrs.is_empty() && block.label.is_none() =>
            {
                cuda_block(&block.block, bindings, captures, source)?;
            }
            _ => {
                return Err(syn::Error::new_spanned(
                    alternative,
                    "expected a plain else block or else if statement",
                ));
            }
        }
    }

    Ok(())
}

fn cuda_for(
    loop_expr: &ExprForLoop,
    bindings: &mut Vec<Binding>,
    captures: &mut Vec<syn::Ident>,
    source: &mut String,
) -> syn::Result<()> {
    if !loop_expr.attrs.is_empty() || loop_expr.label.is_some() {
        return Err(syn::Error::new_spanned(
            loop_expr,
            "expected a for loop without attributes or a label",
        ));
    }
    let rust_name = match &*loop_expr.pat {
        Pat::Wild(wild) if wild.attrs.is_empty() => "_".to_owned(),
        Pat::Ident(ident)
            if ident.attrs.is_empty()
                && ident.by_ref.is_none()
                && ident.mutability.is_none()
                && ident.subpat.is_none() =>
        {
            ident.ident.to_string()
        }
        _ => {
            return Err(syn::Error::new_spanned(
                &loop_expr.pat,
                "expected _ or an unused loop counter name",
            ));
        }
    };
    let (start, end) = match &*loop_expr.expr {
        Expr::Range(syn::ExprRange {
            attrs,
            start: Some(start),
            limits: RangeLimits::HalfOpen(_),
            end: Some(end),
            ..
        }) if attrs.is_empty() => (loop_bound(start)?, loop_bound(end)?),
        _ => {
            return Err(syn::Error::new_spanned(
                &loop_expr.expr,
                "expected a half-open range written as start..end",
            ));
        }
    };
    let name = cuda_local_name(bindings);
    source.push_str(&format!(
        "for (int {name} = {start}; {name} < {end}; ++{name}) "
    ));
    bindings.push(Binding {
        rust_name,
        cuda_name: name,
        kind: BindingKind::LoopCounter,
    });
    cuda_block(&loop_expr.body, bindings, captures, source)?;
    bindings.pop();

    Ok(())
}

fn loop_bound(expr: &Expr) -> syn::Result<i32> {
    let (sign, bound) = match expr {
        Expr::Unary(unary)
            if matches!(unary.op, UnOp::Neg(_)) && unary.attrs.is_empty() =>
        {
            ("-", &*unary.expr)
        }
        _ => ("", expr),
    };
    if let Expr::Lit(literal) = bound
        && let Lit::Int(value) = &literal.lit
        && literal.attrs.is_empty()
        && value.suffix().is_empty()
        && let Ok(bound) = format!("{sign}{}", value.base10_digits()).parse()
    {
        return Ok(bound);
    }

    Err(syn::Error::new_spanned(
        expr,
        "expected an unsuffixed integer literal in the i32 range",
    ))
}

fn cuda_block(
    block: &Block,
    bindings: &mut Vec<Binding>,
    captures: &mut Vec<syn::Ident>,
    source: &mut String,
) -> syn::Result<()> {
    let binding_count = bindings.len();
    source.push_str("{\n");
    cuda_statements(&block.stmts, bindings, captures, source)?;
    bindings.truncate(binding_count);
    source.push('}');

    Ok(())
}

fn cuda_expression(
    expr: &Expr,
    bindings: &[Binding],
    captures: &mut Vec<syn::Ident>,
) -> syn::Result<String> {
    match expr {
        Expr::If(_) => {
            return Err(syn::Error::new_spanned(
                expr,
                "if is only supported as a statement before the final expression",
            ));
        }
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
        Expr::Cast(cast) => {
            if cast.attrs.is_empty()
                && let Type::Path(ty) = &*cast.ty
                && ty.qself.is_none()
                && ty.path.is_ident("f64")
                && let Expr::Path(path) = &*cast.expr
                && path.attrs.is_empty()
                && path.qself.is_none()
                && let Some(ident) = path.path.get_ident()
                && let Some(binding) =
                    find_binding(bindings, &ident.to_string())
                && binding.kind == BindingKind::LoopCounter
            {
                return Ok(format!(
                    "static_cast<double>({})",
                    binding.cuda_name
                ));
            }
            return Err(syn::Error::new_spanned(
                cast,
                "only casts of a for loop counter to f64 are supported",
            ));
        }
        Expr::Path(path) if path.qself.is_none() => {
            if let Some(ident) = path.path.get_ident() {
                let name = ident.to_string();
                if let Some(binding) = find_binding(bindings, &name) {
                    if binding.kind == BindingKind::LoopCounter {
                        return Err(syn::Error::new_spanned(
                            ident,
                            "cast the for loop counter to f64 to use its value",
                        ));
                    }
                    return Ok(binding.cuda_name.clone());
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
        Expr::Unary(unary) => {
            let op = match unary.op {
                UnOp::Neg(_) => "-",
                UnOp::Not(_) => "!",
                _ => {
                    return Err(syn::Error::new_spanned(
                        expr,
                        "only unary negation (-) and logical NOT (!) are supported",
                    ));
                }
            };
            return Ok(format!(
                "({op}{})",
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
                "tanh" => ("tanh", 0),
                "atan2" => ("atan2", 1),
                "exp" => ("exp", 0),
                "ln" => ("log", 0),
                "sqrt" => ("sqrt", 0),
                "abs" => ("fabs", 0),
                "powf" => ("pow", 1),
                "min" => ("fmin", 1),
                "max" => ("fmax", 1),
                _ => {
                    return Err(syn::Error::new_spanned(
                        &call.method,
                        "only sin, cos, tanh, atan2, exp, ln, sqrt, abs, powf, min, and max are supported",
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
                BinOp::Eq(_) => "==",
                BinOp::Ne(_) => "!=",
                BinOp::Lt(_) => "<",
                BinOp::Le(_) => "<=",
                BinOp::Gt(_) => ">",
                BinOp::Ge(_) => ">=",
                BinOp::And(_) => "&&",
                BinOp::Or(_) => "||",
                _ => {
                    return Err(syn::Error::new_spanned(
                        expr,
                        "only scalar arithmetic (+, -, *, /), comparisons (==, !=, <, <=, >, >=), and logical operators (&&, ||) are supported",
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
        "expected a floating-point literal, f64 capture, local variable, scalar arithmetic or comparison, supported mathematical method call, Complex::new(re, im) with f64 components, or parenthesized expression",
    ))
}
