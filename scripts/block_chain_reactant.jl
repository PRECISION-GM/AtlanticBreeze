# Compiled-side setup of the chained-block harness (moved verbatim from block_chain.jl): Reactant model,
# block inputs, adjoint seeds, compile options and the block VJP.
# ---- compiled block primal and VJP (each traced once) ----
build = @elapsed rcase = make(ReactantState());
reactant_model = rcase.model;
results["reactant_build_s"] = build
on_r(a) = Reactant.to_rarray(a)
reactant_input_series = control_inputs(on_r)
reactant_block_inputs(b, gL = 0.0, gD = zeros(nx, nz)) = (;
    useG = on_r([b == 1 && G1_MODE == "derived" ? 0.0 : 1.0]),
    sst = on_r(sst_block(b)),
    cosz = on_r(cosz_block(b)),
    stepidx = on_r(collect(1.0:B)),
    lwp_weights = on_r(lwp_weights),
    ci = reactant_input_series,
    gL = on_r([gL]),
    gD = on_r(gD),
)
reactant_tendencies =
    is_split(reactant_model) ?
    NamedTuple{keys(Gn(reactant_model))}(
        Tuple(on_r(zeros(size(parent(g)))) for g in values(Gn(reactant_model))),
    ) : NamedTuple()
# (17560: a misplaced parenthesis closed Tuple before the generator, making each λ a tuple of scalars)
λ0 = (;
    state = NamedTuple{keys(carried(reactant_model))}(
        Tuple(on_r(zeros(size(interior(f)))) for f in values(carried(reactant_model))),
    ),
    G = is_split(reactant_model) ?
        NamedTuple{keys(Gn(reactant_model))}(
        Tuple(on_r(zeros(size(parent(g)))) for g in values(Gn(reactant_model))),
    ) : NamedTuple(),
)
reactant_controls = on_r(x0);
control_adjoint = on_r(zeros(number_of_controls))
opts = Reactant.CompileOptions(
    raise = true,
    raise_first = true,
    sync = true,
    excluded_passes = ["concat_insert_dim_elementwise"],
)
function vjp!(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
    Enzyme.remake_zero!(model_adjoint)
    dx .= 0
    is_split(m) && map(g -> (g .= 0), values(tendency_adjoint))
    Enzyme.autodiff(
        Enzyme.set_strong_zero(Enzyme.Reverse),
        block_seeded,
        Enzyme.Active,
        Enzyme.Duplicated(m, model_adjoint),
        Enzyme.Duplicated(G, tendency_adjoint),
        Enzyme.Duplicated(x, dx),
        Enzyme.Const(inp),
        Enzyme.Const(λ),
        Enzyme.Const(Δt),
    )
    return nothing
end
