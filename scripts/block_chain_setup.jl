# Shared setup of the chained-block harness (moved verbatim from block_chain.jl; used by block_chain.jl and
# ma30_chain.jl): model, controls, block functions, checkpoints and the native chain.
using Reactant, Enzyme
include("model.jl")
using Oceananigans: initialize!, prognostic_fields
using Oceananigans.Architectures: ReactantState, on_architecture
using Oceananigans.TimeSteppers: reset!, update_state!
using Breeze.TimeSteppers: prepare_first_time_step!, prepare_acoustic_first_time_step!
using Reactant: @trace
using Serialization, Random

const T0 = time()
note(msg; kw...) = (@info msg elapsed_s=round(time() - T0; digits = 1) kw...; flush(stderr))
input = ENV["ATLANTIC_INPUT"];
output = mkpath(ENV["ATLANTIC_OUTPUT"]);
saved = deserialize(ENV["ATLANTIC_STATE"])
nx = parse(Int, get(ENV, "ATLANTIC_NX", "8"));
dx = grid_spacing(100.0);
dt = 1.0
B = parse(Int, get(ENV, "ATLANTIC_BLOCK", "60"));
nb = parse(Int, get(ENV, "ATLANTIC_BLOCKS", "2"))
phases = split(get(ENV, "ATLANTIC_PHASES", "P1,P2,P3"), ",")
fields_in = String.(split(get(ENV, "ATLANTIC_INPUT_FIELDS", "T,q,w,ug,vg"), ","))
G1_MODE = get(ENV, "ATLANTIC_G1", "frozen")
G1_MODE in ("frozen", "derived") || error("ATLANTIC_G1 must be frozen or derived")
const INPUT_SCALE =
    Dict("T" => 1 / 86400, "q" => 1e-3 / 86400, "w" => 1e-3, "ug" => 0.1, "vg" => 0.1)
const INPUT_UNITS =
    Dict("T" => "K s-1", "q" => "kg kg-1 s-1", "w" => "m s-1", "ug" => "m s-1", "vg" => "m s-1")
Reactant.set_default_backend("gpu")
lookup_search = NumericalRadiation.FixedBinarySearch()
function with_large_stack(f)
    task = Task(f, 512 * 1024^2)
    schedule(task)
    return fetch(task)
end

config = TOML.parsefile(joinpath(input, "interval.toml"));
epoch = DateTime(config["epoch"]);
t0 = saved.time
forcing_data = readcsv(joinpath(input, "forcing.csv"));
ftimes = unique(forcing_data[:, 1])
sst_knots = [forcing_data[findfirst(==(t), forcing_data[:, 1]), 8] for t in ftimes]
function interp_w(t)
    w = zeros(length(ftimes))
    i = clamp(searchsortedlast(ftimes, t), 1, length(ftimes) - 1)
    a = clamp((t - ftimes[i]) / (ftimes[i+1] - ftimes[i]), 0, 1)
    w[i] = 1 - a
    w[i+1] = a
    return w
end
step_times(b) = t0 .+ ((b - 1) * B .+ (0:(B-1))) .* dt
all_times = t0 .+ (0:(nb*B-1)) .* dt
active = findall(vec(any(reduce(hcat, interp_w.(all_times)) .!= 0; dims = 2)));
nk = length(active)
sst_block(b) = [sum(interp_w(t) .* sst_knots) for t in step_times(b)]
cosz_block(b) = [
    max(
        Breeze.AtmosphereModels.cos_solar_zenith_angle(
            Breeze.AtmosphereModels.compute_datetime(t, epoch),
            ENA_COORDINATE...,
        ),
        0.0,
    ) for t in step_times(b)
]

surface_temperature(m) = m.radiation.surface_radiation.surface_temperature
# The ecCKD solve reads the per-column workspace array (length nx², filled once at construction by
# initialize_cos_zenith!; update_cos_zenith! is a no-op for FixedCosineZenith). Writing
# radiation.solar_position.cos_zenith, as this harness and window_gradient.jl did up to 006657f, never
# reached the solver: the sun stayed at the construction value for the whole window (audit 20516, Breeze
# 865bc3a BreezeNumericalRadiationExt/radiative_transfer_kernels.jl).
cos_zenith_array(m) = m.radiation.atmospheric_state.cos_zenith
is_split(m) = hasproperty(m.timestepper, :substepper)
radiation_names(m) = Tuple(
    n for n in propertynames(m.radiation) if
    getproperty(m.radiation, n) isa Oceananigans.Fields.AbstractField
)
carried(m) = merge(
    NamedTuple(prognostic_fields(m)),
    NamedTuple{radiation_names(m)}(Tuple(getproperty(m.radiation, n) for n in radiation_names(m))),
)
Gn(m) = m.timestepper.Gⁿ
input_series_of(m) = (;
    T = fterm(m, :ρE, 1).tls,
    q = fterm(m, :ρqᵛ, 1).qls,
    w = fterm(m, :ρqᵛ, 2).velocity,
    ug = fterm(m, :ρv, 1).geostrophic_velocity,
    vg = fterm(m, :ρu, 1).geostrophic_velocity,
)
fterm(m, name, i) = getfield(getfield(getproperty(m.forcing, name), 1)[i], 1)

# The construction cosz persists into the first radiation interval (the IC restore does not refresh the
# build-time radiative fluxes), so build with the window-start value as window_gradient.jl does (probe 20411).
function make(arch)
    c1 = cosz_block(1)[1]
    sp =
        arch isa ReactantState ? FixedCosineZenith(Reactant.to_rarray(fill(c1, nx, nx))) :
        FixedCosineZenith(on_architecture(GPU(), fill(c1, nx, nx)))
    f =
        () -> CUDA.@allowscalar make_case(
            input;
            nx,
            dx,
            architecture = arch,
            solar_position = sp,
            lookup_search,
        )
    return arch isa ReactantState ? with_large_stack(f) : f()
end
native = make(GPU());
native_model = native.model;
nz = length(native.z);
zc = native.z;
dz = diff(native.faces)
base_parent =
    Dict(f => Array(parent(getproperty(native.input_series, Symbol(f)).data)) for f in fields_in)
number_of_controls = length(fields_in) * nz * nk
blk(x, i) = x[((i-1)*nz*nk+1):(i*nz*nk)]
function control_inputs(on)
    Nzp = size(first(values(base_parent)), 3)
    off = (Nzp - nz) ÷ 2
    E = zeros(Nzp, nz)
    for k = 1:nz
        E[off+k, k] = 1
    end
    S = zeros(nk, length(ftimes))
    for (j, a) in enumerate(active)
        S[j, a] = 1
    end
    return (; base = Tuple(on(base_parent[f]) for f in fields_in), E = on(E), S = on(S))
end
function set_inputs!(m, x, ci)
    for (i, f) in enumerate(fields_in)
        P = ci.E * reshape(blk(x, i), nz, nk) * ci.S
        parent(getproperty(input_series_of(m), Symbol(f)).data) .=
            ci.base[i] .+ reshape(P, 1, 1, size(P, 1), size(P, 2))
    end
end
direction(f) = (
    v = zeros(number_of_controls);
    i = findfirst(==(f), fields_in);
    v[((i-1)*nz*nk+1):(i*nz*nk)] .= vec(
        (INPUT_SCALE[f] .* clamp.(1 .- zc ./ 3000, 0, 1)) * ones(nk)',
    );
    v
)

# ---- block functions (shared by native and traced) ----
lwp_of(m, w) = sum(
    (
        interior(m.microphysical_fields.ρqᶜˡ) .+ interior(m.microphysical_fields.ρqʳ) .+
        interior(m.microphysical_fields.ρqʷⁱ)
    ) .* w,
)
rain_of(m) = view(
    interior(m.microphysical_fields.ρqʳ),
    :,
    size(interior(m.microphysical_fields.ρqʳ), 1) ÷ 2,
    :,
)
# Block entry, written out explicitly so that native and compiled blocks run the same operations.
# `prepare_first_time_step!` is not used here because it differs between architectures
# (BreezeReactantExt/Timesteppers.jl; diagnosed from 17570/17571 P2):
#   anelastic (SSP RK3): the Reactant method recomputes radiation at every call, while the native one
#     does so only at iteration 0. Recomputing at a later block entry discards the carried fluxes
#     (17570 block 2: 6.3e-5). Here: no radiation update at entry; the carried fluxes are used, and for
#     block 1 they are the native initial fluxes of the fixed window state (independent of the controls).
#   split explicit (acoustic RK3): the Reactant `maybe_prepare_first_time_step!` is a no-op, while the
#     native one runs `prepare_acoustic_first_time_step!` (transport caches, last_stage_Δt) at iteration 0
#     (17571 block 1: 4.9e-3). Here: call it explicitly at every entry, then write the carried Gⁿ for later
#     blocks — the sequence validated by the fresh-model restart (17543, restore with prepare at
#     iteration > 0 and non-finite last_stage_Δt).
function enter_block!(m, Δt)
    initialize!(m)
    if is_split(m)
        prepare_acoustic_first_time_step!(m, Δt, ())
    else
        m.clock.last_Δt = Δt
        update_state!(m)
    end
    return nothing
end

function block_core!(m, G, x, inp, Δt)
    set_inputs!(m, x, inp.ci)
    # Step-1 boundary values before the entry, so its update_state! sees them (the Reactant maybe_prepare
    # is a no-op). This did not change the block-1 mismatch (18304 bit-identical to 18199); kept as harmless.
    first = ifelse.(inp.stepidx .== 1, 1.0, 0.0)
    parent(surface_temperature(m)) .= sum(inp.sst .* first)
    cos_zenith_array(m) .= sum(inp.cosz .* first)
    enter_block!(m, Δt)
    # Split: carried stage-1 tendencies (17543). useG = 1 replaces the Gⁿ derived at entry by the carried one.
    # Block 1: ATLANTIC_G1=frozen (default) carries the native window-start Gⁿ, part of the fixed window IC,
    # in native and compiled runs alike. ATLANTIC_G1=derived keeps the entry-derived Gⁿ (its input dependence
    # differentiated), but the compiled derivation depends on non-carried scratch arrays: 18394 reran compiled
    # block 1 after earlier executions and got 2.05e-2, 9.8e-3, 1.0e-2, while carried-Gⁿ blocks match 3e-12.
    if is_split(m)
        u = sum(inp.useG)
        for (g, gin) in zip(values(Gn(m)), values(G))
            parent(g) .= (1 - u) .* parent(g) .+ u .* gin
        end
    end
    @trace mincut=true checkpointing=true track_numbers=false for i = 1:size(inp.sst, 1)
        sel = ifelse.(inp.stepidx .== i, 1.0, 0.0)
        parent(surface_temperature(m)) .= sum(inp.sst .* sel)
        cos_zenith_array(m) .= sum(inp.cosz .* sel)
        time_step!(m, Δt)
    end
    return nothing
end
function block_primal(m, G, x, inp, Δt)
    block_core!(m, G, x, inp, Δt)
    return lwp_of(m, inp.lwp_weights), rain_of(m) .+ 0
end
function block_seeded(m, G, x, inp, λ, Δt)
    block_core!(m, G, x, inp, Δt)
    s = sum(inp.gL) * lwp_of(m, inp.lwp_weights)
    s += sum(rain_of(m) .* inp.gD)
    for (n, f) in pairs(carried(m))
        s += sum(interior(f) .* λ.state[n])
    end
    if is_split(m)
        for (n, g) in pairs(Gn(m))
            s += sum(parent(g) .* λ.G[n])
        end
    end
    return s
end

# ---- host-side state handling (works for CuArray- and ConcreteRArray-backed models) ----
hostcopy(a) = Array(a)
snapshot(m) = (;
    state = Dict(n => hostcopy(parent(f)) for (n, f) in pairs(carried(m))),
    G = is_split(m) ? Dict(n => hostcopy(parent(g)) for (n, g) in pairs(Gn(m))) : Dict(),
    time = Float64(m.clock.time),
    iteration = Int(m.clock.iteration),
)
function load!(m, s, put)
    for (n, f) in pairs(carried(m))
        put(parent(f), s.state[n])
    end
    if m.clock.time isa Number && !(m.clock.time isa Reactant.ConcreteRNumber)
        m.clock.time = s.time
        m.clock.iteration = s.iteration
    else
        m.clock.time = typeof(m.clock.time)(s.time)
        m.clock.iteration = typeof(m.clock.iteration)(s.iteration)
    end
    m.clock.stage = 1
end
put_native!(d, h) = copyto!(d, on_architecture(GPU(), h))
put_r!(d, h) =
    try
        copyto!(d, h)
    catch
        copyto!(d, Reactant.to_rarray(h))
    end

# Native reference from the saved window IC: radiation initialized at iteration 0 by the restore sequence.
# Sun for the window-start radiation solve. "window" (default): cos(zenith) at t0, as window_gradient.jl and
# observation_sensitivity.jl (FixedCosineZenith built with the step-1 value). "legacy": the construction value
# 0.5 used by block_chain.jl up to 0715c9c (20041 and earlier). The legacy IC fluxes gave a different MA30
# J than window_gradient.jl from the same window state (20282/20297 vs 20295/20296).
IC_SUN = get(ENV, "ATLANTIC_IC_SUN", "window")
IC_SUN in ("window", "legacy") || error("ATLANTIC_IC_SUN must be window or legacy")
# Restored-state radiation: window-start sun and SST are set before the restore, so the iteration-0
# solve in update_state! (Breeze radiation_update_due: iteration 0, stage 1) uses the restored cloudy
# prognostics, the absolute time t0, cos(zenith) at t0 and the window-start SST. The next solves are the
# scheduled ones in the steps that begin at iterations 30, 60, … (verified 20516: flux changes at steps 31, 61).
function native_ic!(m)
    IC_SUN == "window" && (cos_zenith_array(m) .= cosz_block(1)[1])
    parent(surface_temperature(m)) .= sst_block(1)[1]
    for (name, f) in pairs(prognostic_fields(m))
        interior(f) .= on_architecture(GPU(), saved.fields[String(name)])
    end
    reset!(m.clock)
    m.clock.time = t0
    initialize!(m)
    update_state!(m)
    prepare_first_time_step!(m, dt)
end
lwp_weights = reshape(1000 .* dz ./ nx^2, 1, 1, :)
rng = MersenneTwister(1);
aL = randn(rng, nb);
aD = [randn(rng, nx, nz) ./ (nx * nz) for _ = 1:nb]   # linear test functional
on_n(a) = on_architecture(GPU(), a)
native_input_series = control_inputs(on_n)
native_block_inputs(b, gL = 0.0, gD = zeros(nx, nz)) = (;
    useG = on_n([b == 1 && G1_MODE == "derived" ? 0.0 : 1.0]),
    sst = on_n(sst_block(b)),
    cosz = on_n(cosz_block(b)),
    stepidx = on_n(collect(1.0:B)),
    lwp_weights = on_n(lwp_weights),
    ci = native_input_series,
    gL = on_n([gL]),
    gD = on_n(gD),
)
Gzero(m) = is_split(m) ? map(g -> similar(g), Gn(m)) : NamedTuple()
function native_chain(x; restart = false)
    native_ic!(native_model)
    ckpt = [snapshot(native_model)]
    J = 0.0
    recs = []
    for b = 1:nb
        if restart && b > 1
            s = ckpt[end]
            load!(native_model, s, put_native!)
        end
        G =
            is_split(native_model) ?
            NamedTuple{keys(Gn(native_model))}(
                Tuple(on_n(ckpt[end].G[n]) for n in keys(Gn(native_model))),
            ) : NamedTuple()
        L, R = block_primal(native_model, G, on_n(x), native_block_inputs(b), dt)
        J += aL[b] * L + sum(Array(R) .* aD[b])
        push!(recs, (L, Array(R)))
        push!(ckpt, snapshot(native_model))
    end
    return J, ckpt, recs
end
results = Dict{String,Any}(
    "block1_Gn" => G1_MODE,
    "ic_sun" => IC_SUN,
    "nx" => nx,
    "B" => B,
    "nb" => nb,
    "dynamics" => string(native.dynamics),
    "fields" => fields_in,
    "active_knot_times_s" => ftimes[active],
    "carried" => string(keys(carried(native_model))) * (is_split(native_model) ? " + Gⁿ" : ""),
    "commit" => get(ENV, "ATLANTIC_COMMIT", "unknown"),
)
save() = open(io -> TOML.print(io, results), joinpath(output, "block_chain.toml"), "w")

# Comparison of two checkpoints (Codex 04:10 / 06:14 validation additions).
# For every carried field and, for split-explicit dynamics, every stage tendency in Gⁿ:
#     relative difference = max |candidate − reference| / max(max |reference|, eps())
# (field-wise maximum norm, normalised by the reference field's own maximum), and whether the
# candidate is finite everywhere. The worst value over all fields is what the gate below uses.
function compare_checkpoints(candidate, reference)
    relative_difference(a, b) = maximum(abs.(a .- b)) / max(maximum(abs.(b)), eps())
    state_differences = Dict(String(n) => relative_difference(candidate.state[n], reference.state[n]) for n in keys(reference.state))
    tendency_differences = Dict(String(n) => relative_difference(candidate.G[n], reference.G[n]) for n in keys(reference.G))
    all_finite = all(all(isfinite, a) for a in values(candidate.state)) && all(all(isfinite, a) for a in values(candidate.G))
    worst_state = maximum(values(state_differences))
    worst_tendency = isempty(tendency_differences) ? 0.0 : maximum(values(tendency_differences))
    return (; worst_state, worst_tendency, all_finite, state_differences, tendency_differences)
end
summary_line(c) = "state_worst_rel=$(c.worst_state) Gⁿ_worst_rel=$(c.worst_tendency) finite=$(c.all_finite)"
