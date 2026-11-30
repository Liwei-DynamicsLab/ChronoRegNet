if VERSION < v"0.6.0" || VERSION >= v"0.7.0"
    error("Official legacy CYCLOPS requires Julia 0.6.x")
end

using StatsBase
using MultivariateStats
using Distributions

vendor_root = ARGS[1]
expression_csv = ARGS[2]
seed_file = ARGS[3]
raw_phase_tsv = ARGS[4]
selected_seed_tsv = ARGS[5]
metrics_tsv = ARGS[6]
n_trials = parse(Int, ARGS[7])
seed = parse(Int, ARGS[8])

program_dir = joinpath(vendor_root, "PNAS_CYCLOPS_PROGRAM_SCRIPTS_REVISION_UPLOAD")
include(joinpath(program_dir, "CYCLOPS_v6_2a_AutoEncoderModule.jl"))
include(joinpath(program_dir, "CYCLOPS_v6_2a_Seed.jl"))
include(joinpath(program_dir, "CYCLOPS_v6_2a_PreNPostprocessModule.jl"))
using CYCLOPS_v6_2a_AutoEncoderModule
using CYCLOPS_v6_2a_Seed
using CYCLOPS_v6_2a_PreNPostprocessModule

srand(seed)
full_data = readcsv(expression_csv)
seed_symbols = filter(x -> length(strip(x)) > 0, readlines(seed_file))
selected_symbols, selected_data = getseed(full_data, seed_symbols, .75, .07, 0.0, .99)
if size(selected_data, 1) < 3
    error("CYCLOPS retained fewer than three variable liver seed genes")
end
seed_dispersion = dispersion!(selected_data)
outs, normalized_seed_data = GetEigenGenes(seed_dispersion, .85, .03, 30)
estimated_phase, bestnet, global_metrics = CYCLOPS_Order(outs, normalized_seed_data, n_trials)
estimated_phase = mod.(estimated_phase + 2*pi, 2*pi)

open(raw_phase_tsv, "w") do handle
    write(handle, "row_index\traw_phase_rad\n")
    for index = 1:length(estimated_phase)
        write(handle, string(index, "\t", estimated_phase[index], "\n"))
    end
end

open(selected_seed_tsv, "w") do handle
    write(handle, "gene\n")
    for gene in vec(selected_symbols)
        write(handle, string(gene, "\n"))
    end
end

open(metrics_tsv, "w") do handle
    write(handle, "index\tvalue\n")
    for index = 1:length(global_metrics)
        write(handle, string(index, "\t", global_metrics[index], "\n"))
    end
end
