# Score proposals on the same cloudy window as the derivative calculation.
include("short_window.jl")
include("trials.jl")

source_gradient = deserialize(ENV["ATL_DIRECTION"])
results = calibrate_from_gradient(compiled_cost, simulation, initial, frozen, objective,
                                  case, source_gradient, output; full_day = false)
measurements["calibration_complete"] = true
measurements["gradient_source"] = basename(ENV["ATL_DIRECTION"])
save_measurements()
stage("calibration_done")
