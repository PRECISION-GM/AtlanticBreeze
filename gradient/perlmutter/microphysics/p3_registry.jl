# cand-1212-p3full: P3 parameter registry (stdlib only). Single source: p3_registry.tsv (also rendered to P3_REGISTRY.md).
# The runtime leaf holds one multiplier per row of class "runtime", in file order; theta_i = log(multiplier_i), so
# theta0 = 0 is the reference value for each registered parameter (value = default * exp(theta)).
const P3_REGISTRY_FILE = joinpath(@__DIR__, "p3_registry.tsv")
const P3_REGISTRY = let L = readlines(P3_REGISTRY_FILE), h = Symbol.(split(L[1], '\t'))
    [NamedTuple{Tuple(h)}(Tuple(String.(split(l, '\t')))) for l in L[2:end] if !isempty(l)]
end
const P3_RUNTIME = [r for r in P3_REGISTRY if r.class == "runtime"]
const P3T_NAMES = Tuple(r.name for r in P3_RUNTIME)
const P3T_N = length(P3T_NAMES)
const P3T_MULT_LO = [parse(Float64, r.mult_lo) for r in P3_RUNTIME]      # validity bounds of the multiplier
const P3T_MULT_HI = [parse(Float64, r.mult_hi) for r in P3_RUNTIME]
const P3T_PRIOR_SIGMA = [parse(Float64, r.prior_sigma_log) for r in P3_RUNTIME]   # Gaussian prior sd of theta (regularisation scale)
p3t_index(name) = something(findfirst(==(String(name)), P3T_NAMES), 0)
function p3t_check_bounds(mult)
    length(mult) == P3T_N || error("P3 parameter vector has length $(length(mult)), registry has $(P3T_N)")
    for i in 1:P3T_N
        (isfinite(mult[i]) && P3T_MULT_LO[i] * (1 - 1e-12) <= mult[i] <= P3T_MULT_HI[i] * (1 + 1e-12)) ||
            error("FAIL-CLOSED: P3 multiplier $(P3T_NAMES[i]) = $(mult[i]) outside its registry bounds [$(P3T_MULT_LO[i]), $(P3T_MULT_HI[i])]")
    end
    # coupled constraint: the rain slope limiter must stay ordered and inside the tabulated log10(lambda) range (2.5, 5.5)
    lo = 500.0 * mult[p3t_index("minimum_rain_slope")]; hi = 100000.0 * mult[p3t_index("maximum_rain_slope")]
    (10.0^2.5 < lo < hi < 10.0^5.5) || error("FAIL-CLOSED: rain slope bounds ($lo, $hi) leave the rain table range or are not ordered")
    dlo = 1e-6 * mult[p3t_index("minimum_mean_droplet_diameter")]; dhi = 40e-6 * mult[p3t_index("maximum_mean_droplet_diameter")]
    dlo < dhi || error("FAIL-CLOSED: cloud mean-diameter bounds not ordered")
    return true
end

# ---- cand-1212-p3full2 (phase 2) additions; everything above is the phase-1 file unchanged ----
# Leaf layout: [ P3T_N multipliers | 3 x P3F2_NT regenerated rain-table increments (mass velocity, number velocity, evaporation) ].
# The table block is a DERIVED quantity (p3t_leaf in p3_phase2.jl), never an independent coordinate: the harness pulls its
# cotangent back to theta with the exact table Jacobian (p3t_gtheta).
import SHA
const P3F2_NT = 200                              # rain table nodes (tabulate_rain_from_quadrature lambda_points)
const P3F2_LOG_LAMBDA = (2.5, 5.5)               # its log10(lambda) range
const P3T_LEAF_N = P3T_N + 3 * P3F2_NT
const P3F2_OFF_M, P3F2_OFF_N, P3F2_OFF_E = P3T_N, P3T_N + P3F2_NT, P3T_N + 2 * P3F2_NT
const P3F2_LAW_NAMES = (("rain_fall_speed_branch_scale_$b" for b in 1:3)..., ("rain_fall_speed_branch_exponent_$b" for b in 1:3)...,
    ("rain_fall_speed_transition_diameter_$b" for b in 1:3)..., "rain_fall_speed_plateau_velocity")
const P3F2_LAW_IDX = [p3t_index(n) for n in P3F2_LAW_NAMES]
all(>(0), P3F2_LAW_IDX) || error("registry lacks a fall-speed law row")
p3f2_pivot(name) = parse(Float64, P3_RUNTIME[p3t_index(name)].pivot)
const P3T_TRUST_LO = [parse(Float64, r.trust_lo) for r in P3_RUNTIME]     # conservative first trust region (engineering)
const P3T_TRUST_HI = [parse(Float64, r.trust_hi) for r in P3_RUNTIME]
# Registry hash: names, order, transforms, defaults, pivots and bounds of the runtime rows plus the leaf layout. Travels with
# every checkpoint and gradient file; a resume with another registry is refused.
const P3T_REGISTRY_HASH = bytes2hex(SHA.sha256(join((join((r.name, r.container, r.symbol, r.default, r.transform, r.mult_lo, r.mult_hi, r.pivot), "|")
    for r in P3_RUNTIME), "\n") * "\nleaf=$(P3T_LEAF_N);nt=$(P3F2_NT);range=$(P3F2_LOG_LAMBDA)"))
const p3t_check_bounds_phase1 = p3t_check_bounds
function p3t_check_bounds2(mult)
    p3t_check_bounds_phase1(mult)
    d = (134.43e-6, 1511.64e-6, 3477.84e-6) .* (mult[P3F2_LAW_IDX[7]], mult[P3F2_LAW_IDX[8]], mult[P3F2_LAW_IDX[9]])
    (0 < d[1] < d[2] < d[3]) || error("FAIL-CLOSED: rain fall-speed transition diameters $d not strictly increasing")
    # the exact edge integrals assume each edge stays inside its own interval between the neighbouring STOCK edges' boxes
    all(0.7 * (1 - 1e-12) <= mult[i] <= 1.4 * (1 + 1e-12) for i in P3F2_LAW_IDX[7:9]) || error("FAIL-CLOSED: transition-diameter multiplier outside 0.7..1.4")
    return true
end

# ---- enabled-coordinate mask (Codex 08:24 audit) ----
# rain_fall_speed_scale (joint) is EXACTLY the sum direction of the three branch scales and the plateau, so the two sets
# must never be fitted together. Two modes; the mask is persisted (registry column default_enabled = mode :joint, the arm
# state carries the mask and its hash) and asserted fail-closed before any training step.
const P3T_I_JOINT = p3t_index("rain_fall_speed_scale")
const P3T_I_AMPLITUDES = [P3F2_LAW_IDX[1], P3F2_LAW_IDX[2], P3F2_LAW_IDX[3], P3F2_LAW_IDX[10]]
const P3T_I_ACTIVATION = findall(r -> r.container == "AerosolActivation", P3_RUNTIME)
length(P3T_I_ACTIVATION) == 3 || error("expected three fixed aerosol activation parameters")

# Warm-rain calibration excludes fall speeds, their air-density correction, aerosol
# activation, and ice parameters. Cloud size/shape parameters remain active because
# they enter warm-rain formation. Sedimentation still responds to the evolving state.
const P3T_WARM_RAIN_NAMES = (
    "autoconversion_coefficient", "accretion_coefficient",
    "rain_self_collection_coefficient", "rain_breakup_diameter_threshold",
    "rain_breakup_coefficient", "initial_rain_drop_mass",
    "minimum_rain_slope", "maximum_rain_slope",
    "maximum_mean_droplet_diameter", "minimum_mean_droplet_diameter",
    "rain_ventilation_constant_coefficient", "rain_ventilation_reynolds_coefficient",
    "cloud_relative_dispersion_number_coefficient", "cloud_relative_dispersion_intercept",
    "autoconversion_exponent_cloud", "autoconversion_exponent_droplet", "accretion_exponent",
)
all(name -> p3t_index(name) > 0, P3T_WARM_RAIN_NAMES) || error("registry lacks a warm-rain parameter")

function p3t_enabled_mask(mode::Symbol = :joint)
    mode === :warm_rain && return [name in P3T_WARM_RAIN_NAMES for name in P3T_NAMES]
    mode in (:joint, :individual) || error("fall-amplitude mode must be :joint or :individual")
    m = trues(P3T_N)
    m[P3T_I_ACTIVATION] .= false
    mode === :joint ? (m[P3T_I_AMPLITUDES] .= false) : (m[P3T_I_JOINT] = false)
    return m
end
all(i -> startswith(P3_RUNTIME[i].default_enabled, "yes") == p3t_enabled_mask(:joint)[i], 1:P3T_N) || error("registry default_enabled column differs from p3t_enabled_mask(:joint)")
p3t_mask_hash(mask) = bytes2hex(SHA.sha256(P3T_REGISTRY_HASH * "|" * join(Int.(mask))))
function p3t_assert_mask(mask)
    (length(mask) == P3T_N && eltype(mask) == Bool) || error("FAIL-CLOSED: P3 mask must be $(P3T_N) Bools")
    (mask[P3T_I_JOINT] && any(mask[P3T_I_AMPLITUDES])) && error("FAIL-CLOSED: the joint rain_fall_speed_scale and an individual fall amplitude are both enabled (exactly redundant direction)")
    any(mask[P3T_I_ACTIVATION]) && error("Aerosol activation parameters must stay fixed")
    return true
end
# Arm state for checkpoints / iterates: order, registry hash, mask and mask hash travel together.
p3t_arm_state(theta, mask) = (p3t_assert_mask(mask); (; names = collect(P3T_NAMES), registry_hash = P3T_REGISTRY_HASH, mask = collect(Bool, mask),
    mask_hash = p3t_mask_hash(mask), theta = collect(Float64, theta)))
function p3t_assert_arm_state(st, mask)
    (st.registry_hash == P3T_REGISTRY_HASH && st.names == collect(P3T_NAMES)) || error("FAIL-CLOSED: arm state was written with another P3 registry / order")
    (st.mask == collect(Bool, mask) && st.mask_hash == p3t_mask_hash(mask)) || error("FAIL-CLOSED: arm state mask differs from the enabled-coordinate mask of this run")
    return true
end
# Call before EVERY training step that moves P3 (arms B, C): mask valid, masked coordinates at the prior before and after,
# candidate inside the validity box and the coupled constraints.
function p3t_assert_training_step(theta_old, theta_new, mask)
    p3t_assert_mask(mask)
    (length(theta_old) == P3T_N && length(theta_new) == P3T_N && all(isfinite, theta_new)) || error("FAIL-CLOSED: theta length / finiteness")
    for i in 1:P3T_N
        mask[i] || (theta_old[i] == 0 && theta_new[i] == 0) || error("FAIL-CLOSED: masked P3 coordinate $(P3T_NAMES[i]) is not at its prior (old $(theta_old[i]), new $(theta_new[i]))")
    end
    return p3t_check_bounds2(exp.(theta_new))
end
p3t_masked_gradient(g, mask) = (p3t_assert_mask(mask); g .* mask)

"""
    p3t_set_warm_rain!(leaf, theta, enabled)

Set the enabled warm-rain log-multipliers, restoring every other multiplier to its
baseline and every rain-table increment to zero. `enabled` is the index list from
`p3t_enabled_mask(:warm_rain)`. Array writes stay on the leaf's device.
"""
function p3t_set_warm_rain!(leaf, theta, enabled)
    length(leaf) == P3T_LEAF_N || throw(DimensionMismatch("P3 leaf length"))
    length(theta) == length(enabled) || throw(DimensionMismatch("warm-rain control count"))
    fill!(view(leaf, 1:P3T_N), 1)
    fill!(view(leaf, P3T_N + 1:P3T_LEAF_N), 0)
    view(leaf, enabled) .= exp.(theta)
    return nothing
end
