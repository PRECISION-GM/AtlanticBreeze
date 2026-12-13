# Reuse the staged physics VJP with additive observation state seeds at their real timestamps.
# This is a NEW seven-component reverse driver: no legacy J_LWP/J_DWP aliases and no old gL/gD contribution.
# Include after actual frozen expanded objective/local-pullback gates and existing block_chain_reactant/staged setup.
function expanded_reverse_sweep(physics_vjp,plan,radar_parameters,theta,minute_list;
        arm::Symbol, replay_minute, linearization_control_hash::String, checkpoint_writer=nothing, initial=nothing,
        components=(:J,),stop_time=Inf,stop_margin=1800.)
    arm in (:forcing,:joint)||error("unknown calibration arm")
    all(c->c in (ExpandedObservationAdapter.COMPONENTS...,:J),components)||error("unknown expanded gradient component")
    length(unique(components))==length(components)||error("duplicate gradient component")
    isempty(linearization_control_hash)&&error("exact forcing linearisation hash required")
    if initial!==nothing
        for (key,expected) in ((:objective_id,plan.objective.targets.objective_id),(:target_hash,plan.objective.targets.target_hash),
                (:linearization_control_hash,linearization_control_hash),(:theta,theta),(:arm,arm),
                (:operator_metadata,plan.objective.metadata),(:components,collect(components)))
            hasproperty(initial,key)&&getproperty(initial,key)==expected||error("expanded checkpoint provenance mismatch $key")
        end
    end
    # Host-owned inactive lambdas keep7 component cotangents out of GPU memory simultaneously.
    hostzero()=(;state=NamedTuple{keys(carried(reactant_model))}(Tuple(zeros(size(interior(f))) for f in values(carried(reactant_model)))),G=NamedTuple())
    lambdas=initial===nothing ? Dict(c=>hostzero() for c in components) : deepcopy(initial.lambda)
    gx=initial===nothing ? Dict(c=>zeros(number_of_controls) for c in components) : deepcopy(initial.gx)
    gtheta=initial===nothing ? Dict(c=>zeros(length(theta)) for c in components) : deepcopy(initial.gtheta)
    device_lambda=(;state=map(on_r,hostzero().state),G=NamedTuple())
    zero_rain=zeros(nx,nz)
    completed_minutes=initial!==nothing && hasproperty(initial,:minutes) ? copy(initial.minutes) : Int[]
    last_minute_s=initial!==nothing&&hasproperty(initial,:last_minute_s) ? initial.last_minute_s : 0.
    for minute in minute_list
        if time()+max(stop_margin,1.5last_minute_s)>stop_time
            println("EXPANDED_BUDGET_STOP next_minute=",minute," previous_minute_s=",last_minute_s);flush(stdout)
            break
        end
        minute_start=time()
        entries=replay_minute(minute)
        length(entries)==60||error("expected60 exact native step-entry checkpoints")
        for j=60:-1:1
            b=(minute-1)*60+j
            for c in components
                local_delta=ExpandedTrajectoryObjective.observation_event_pullback!(plan,c,b,
                    RadarRecordBridge.radar_record_pullback,radar_parameters)
                ExpandedTrajectoryObjective.scatter_observation!(lambdas[c],local_delta)
                for k in keys(device_lambda.state);copyto!(getproperty(device_lambda.state,k),getproperty(lambdas[c].state,k));end
                load_compiled!(entries[j])
                # All expanded L/D seeds are already part of lambda; old record outputs must remain unseeded.
                physics_vjp(reactant_model,model_adjoint,reactant_tendencies,tendency_adjoint,
                    reactant_controls,control_adjoint,reactant_block_inputs(b,0.0,zero_rain),device_lambda,dt)
                dx=Array(control_adjoint)
                all(isfinite,dx)||error("nonfinite full forcing gradient atstep$b/$c")
                gx[c].+=dx
                gm=Array(p3t_array(model_adjoint))
                all(isfinite,gm)||error("nonfinite P3 multiplier gradient atstep$b/$c")
                # Observation operator fall-speed multipliers are fixed, distinct from P3 auto/accretion.
                # Thus their direct term is zero in these two activeP3 coordinates; state chain is retained.
                arm===:joint&&(gtheta[c].+=exp.(theta).*gm)
                for (k,f) in pairs(carried(model_adjoint))
                    copyto!(getproperty(lambdas[c].state,k),Array(interior(f)))
                end
                all(a->all(isfinite,a),values(lambdas[c].state))||error("nonfinite carried lambda atstep$b/$c")
            end
        end
        last_minute_s=time()-minute_start
        push!(completed_minutes,minute)
        checkpoint_writer===nothing||checkpoint_writer(minute,(;gx,gtheta,lambda=lambdas,minutes=copy(completed_minutes),last_minute_s,
            objective_id=plan.objective.targets.objective_id,target_hash=plan.objective.targets.target_hash,
            operator_metadata=plan.objective.metadata,linearization_control_hash,theta=copy(theta),arm,components=collect(components)))
        println("EXPANDED_REVERSE minute=",minute," components=",components);flush(stdout)
    end
    weights=(plan.objective.config.base.weights...,plan.objective.config.radar_weights...)
    complete_components=all(c->c in components,ExpandedObservationAdapter.COMPONENTS)
    combined_x=:J in components ? copy(gx[:J]) : complete_components ? sum(weights[i].*gx[c] for (i,c) in enumerate(ExpandedObservationAdapter.COMPONENTS)) : nothing
    combined_theta=:J in components ? copy(gtheta[:J]) : complete_components ? sum(weights[i].*gtheta[c] for (i,c) in enumerate(ExpandedObservationAdapter.COMPONENTS)) : nothing
    (;gx,gtheta,combined_x,combined_theta,lambda=lambdas,arm,last_minute_s,
        complete=sort(unique(completed_minutes))==collect(1:(nb÷60)),minutes=completed_minutes,components=collect(components))
end
