//! Rewrites a compute shader so that a dispatch can be run in slices.
//!
//! A slice is a smaller dispatch, so the shader would see workgroup ids that
//! start at zero again and the slice's own `num_workgroups`. Each entry point
//! is therefore turned into an ordinary function, and a new entry point of the
//! same name calls it with corrected built-ins:
//!
//! ```text
//! global_invocation_id + base * workgroup_size
//! workgroup_id         + base
//! num_workgroups       = the workgroup counts of the whole dispatch
//! ```
//!
//! `base` and the counts are immediate data, set for every slice. The body of
//! the shader is not touched, and shader authors need to know nothing of this.

use wgpu::naga;

use naga::{
    AddressSpace, BinaryOperator, Binding, Block, BuiltIn, Expression, Function, FunctionArgument,
    GlobalVariable, Handle, Literal, Module, Scalar, ShaderStage, Span, Statement, StructMember,
    Type, TypeInner, VectorSize,
};

/// Bytes of immediate data a rewritten shader reads.
pub(super) const IMMEDIATE_BYTES: u32 = 32;

/// The immediate data for one slice: two `vec3<u32>` at offsets 0 and 16.
pub(super) fn immediates(base: [u32; 3], groups: (u32, u32, u32)) -> [u32; 8] {
    [
        base[0], base[1], base[2], 0, groups.0, groups.1, groups.2, 0,
    ]
}

/// Parse `source` and rewrite its compute entry points.
///
/// `None` if the source does not parse (wgpu then reports the error for the
/// original) or already uses immediate data of its own.
pub(super) fn rewrite(source: &str) -> Option<Module> {
    let mut module = naga::front::wgsl::parse_str(source).ok()?;
    let has_immediates = module
        .global_variables
        .iter()
        .any(|(_, var)| var.space == AddressSpace::Immediate);
    if has_immediates {
        return None;
    }

    let vec3u = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );
    let member = |name: &str, offset| StructMember {
        name: Some(name.into()),
        ty: vec3u,
        binding: None,
        offset,
    };
    let slice_ty = module.types.insert(
        Type {
            name: Some("DispatchSlice".into()),
            inner: TypeInner::Struct {
                members: vec![member("base", 0), member("groups", 16)],
                span: IMMEDIATE_BYTES,
            },
        },
        Span::UNDEFINED,
    );
    let slice = module.global_variables.append(
        GlobalVariable {
            name: Some("dispatch_slice".into()),
            space: AddressSpace::Immediate,
            binding: None,
            ty: slice_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut entry_points = std::mem::take(&mut module.entry_points);
    for entry in &mut entry_points {
        if entry.stage != ShaderStage::Compute || entry.workgroup_size_overrides.is_some() {
            return None;
        }
        let wrapper = wrap(
            &mut module,
            &mut entry.function,
            slice,
            vec3u,
            entry.workgroup_size,
        );
        entry.function = wrapper;
    }
    module.entry_points = entry_points;
    Some(module)
}

/// Move `original` into the module as an ordinary function and return the
/// entry function that calls it.
fn wrap(
    module: &mut Module,
    original: &mut Function,
    slice: Handle<GlobalVariable>,
    vec3u: Handle<Type>,
    workgroup_size: [u32; 3],
) -> Function {
    let mut body_fn = std::mem::take(original);
    let mut wrapper = Function {
        name: body_fn.name.clone(),
        arguments: body_fn.arguments.clone(),
        diagnostic_filter_leaf: body_fn.diagnostic_filter_leaf,
        ..Function::default()
    };
    for argument in &mut body_fn.arguments {
        argument.binding = None;
    }
    if let Some(name) = &mut body_fn.name {
        name.push_str("_body");
    }

    let exprs = &mut wrapper.expressions;
    let mut add = |e: Expression| exprs.append(e, Span::UNDEFINED);

    // Expressions that exist without being evaluated come first; the rest is
    // evaluated by one `Emit`.
    let arguments: Vec<_> = (0..wrapper.arguments.len() as u32)
        .map(|i| add(Expression::FunctionArgument(i)))
        .collect();
    let slice = add(Expression::GlobalVariable(slice));
    let sizes = workgroup_size.map(|n| add(Expression::Literal(Literal::U32(n))));

    let base_ptr = add(Expression::AccessIndex {
        base: slice,
        index: 0,
    });
    let base = add(Expression::Load { pointer: base_ptr });
    let groups_ptr = add(Expression::AccessIndex {
        base: slice,
        index: 1,
    });
    let groups = add(Expression::Load {
        pointer: groups_ptr,
    });
    let size = add(Expression::Compose {
        ty: vec3u,
        components: sizes.to_vec(),
    });
    let first_invocation = add(Expression::Binary {
        op: BinaryOperator::Multiply,
        left: base,
        right: size,
    });

    let mut correct = |value: Handle<Expression>, binding: Option<&Binding>| {
        let mut plus = |right| {
            add(Expression::Binary {
                op: BinaryOperator::Add,
                left: value,
                right,
            })
        };
        match binding {
            Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)) => plus(first_invocation),
            Some(Binding::BuiltIn(BuiltIn::WorkGroupId)) => plus(base),
            Some(Binding::BuiltIn(BuiltIn::NumWorkGroups)) => groups,
            _ => value,
        }
    };

    // An entry point takes built-ins as plain arguments or as struct members.
    let mut call_arguments = Vec::with_capacity(arguments.len());
    let mut structs = Vec::new();
    for (&value, FunctionArgument { ty, binding, .. }) in arguments.iter().zip(&wrapper.arguments) {
        match &module.types[*ty].inner {
            TypeInner::Struct { members, .. } if binding.is_none() => {
                structs.push((call_arguments.len(), *ty, members.clone()));
                call_arguments.push(value);
            }
            _ => call_arguments.push(correct(value, binding.as_ref())),
        }
    }
    let exprs = &mut wrapper.expressions;
    for (at, ty, members) in structs {
        let components = members
            .iter()
            .enumerate()
            .map(|(i, member)| {
                let value = exprs.append(
                    Expression::AccessIndex {
                        base: call_arguments[at],
                        index: i as u32,
                    },
                    Span::UNDEFINED,
                );
                let sum = |right| Expression::Binary {
                    op: BinaryOperator::Add,
                    left: value,
                    right,
                };
                match member.binding {
                    Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)) => {
                        exprs.append(sum(first_invocation), Span::UNDEFINED)
                    }
                    Some(Binding::BuiltIn(BuiltIn::WorkGroupId)) => {
                        exprs.append(sum(base), Span::UNDEFINED)
                    }
                    Some(Binding::BuiltIn(BuiltIn::NumWorkGroups)) => groups,
                    _ => value,
                }
            })
            .collect();
        call_arguments[at] = exprs.append(Expression::Compose { ty, components }, Span::UNDEFINED);
    }

    let evaluated = exprs.range_from(arguments.len() + 1 + sizes.len());
    let function = module.functions.append(body_fn, Span::UNDEFINED);
    let mut body = Block::new();
    body.push(Statement::Emit(evaluated), Span::UNDEFINED);
    body.push(
        Statement::Call {
            function,
            arguments: call_arguments,
            result: None,
        },
        Span::UNDEFINED,
    );
    body.push(Statement::Return { value: None }, Span::UNDEFINED);
    wrapper.body = body;
    wrapper
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate(name: &str, module: &Module) {
        if let Err(e) = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(module)
        {
            panic!("{name}: rewritten shader is invalid: {e:?}");
        }
    }

    /// Every shader of the workspace must be sliceable: one that is not could
    /// hold the GPU for as long as its dispatch takes.
    #[test]
    fn every_shader_of_the_workspace_can_be_sliced() {
        fn visit(dir: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    visit(&path, found);
                } else if path.extension().is_some_and(|e| e == "wgsl") {
                    found.push(path);
                }
            }
        }
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut found = Vec::new();
        visit(&crates, &mut found);
        let mut checked = 0;
        for path in found {
            let source = std::fs::read_to_string(&path).unwrap();
            if !source.contains("@compute") {
                continue;
            }
            let name = path.display().to_string();
            // Templates with placeholders are filled in at run time.
            if naga::front::wgsl::parse_str(&source).is_err() {
                eprintln!("not plain WGSL: {name}");
                continue;
            }
            let module = rewrite(&source).unwrap_or_else(|| panic!("{name}: not rewritten"));
            validate(&name, &module);
            checked += 1;
        }
        assert!(checked > 80, "only {checked} shaders found");
    }

    #[test]
    fn built_ins_in_a_struct_are_corrected() {
        let module = rewrite(
            "struct In {
                @builtin(workgroup_id) wid: vec3<u32>,
                @builtin(local_invocation_index) li: u32,
                @builtin(global_invocation_id) gid: vec3<u32>,
             }
             @group(0) @binding(0) var<storage, read_write> out: array<u32>;
             @compute @workgroup_size(4)
             fn main(in: In, @builtin(num_workgroups) n: vec3<u32>) {
                 out[in.gid.x] = in.wid.x + in.li + n.x;
             }",
        )
        .unwrap();
        validate("struct", &module);
    }

    #[test]
    fn a_shader_with_its_own_immediates_is_left_alone() {
        assert!(
            rewrite(
                "var<immediate> k: u32;
                 @compute @workgroup_size(1) fn main() { let x = k; }"
            )
            .is_none()
        );
    }
}
