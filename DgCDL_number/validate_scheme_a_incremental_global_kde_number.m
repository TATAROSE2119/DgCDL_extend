% VALIDATE_SCHEME_A_INCREMENTAL_GLOBAL_KDE_NUMBER
% Purpose:
%   Validate Scheme A: an incremental global KDE control-limit update for
%   DgCDL on the five-mode number_data dataset. When mode m arrives, only
%   its current normal training samples and stage dictionary D^(m) are used
%   to calculate the current residual KDE CDF F_cur^(m). The global CDF is
%   recursively updated as
%
%     F_global^(m) = (1 - omega_m) F_global^(m-1)
%                    + omega_m F_cur^(m),
%     omega_m = N_m / (N_1 + ... + N_m),
%
%   and the unified control limit is
%
%     J_R^(m) = inverse_F_global^(m)(1 - alpha).
%
%   Historical raw samples and historical residual vectors are not retained
%   by the proposed branch. Only a fixed-resolution residual grid, its global
%   CDF values, and the cumulative sample count are retained. Online fault
%   decisions use one final dictionary and one final unified control limit;
%   no mode identification or mode-specific threshold selection is used.
%
% Inputs and where they are loaded from:
%   1) Stage dictionaries, final dictionaries, variant names, and sparsity:
%      DgCDL_number/ablation_results/DgCDL_ablation_number_results.mat
%      This file is produced by DgCDL_number/DgCDL_ablation_number.m. If it
%      is missing, this script runs DgCDL_ablation_number.m first.
%   2) Sequential normal training data:
%      number_data/mode1_train.mat ... number_data/mode5_train.mat
%   3) Independent normal and faulty test data:
%      number_data/mode1_test_normal.mat ... mode5_test_normal.mat
%      number_data/mode1_test_fault.mat  ... mode5_test_fault.mat
%
% Validation methods:
%   1) IncrementalGlobalKDE:
%      Proposed Scheme A. Recursively blend current-mode KDE CDFs and retain
%      only the compact CDF state.
%   2) PooledStageResidualKDE (validation only):
%      Pool all stage-conditioned residual scalars and fit one KDE. This
%      quantifies the effect of compact CDF recursion versus scalar storage.
%   3) FinalDictionaryOracle (validation only):
%      Re-read all historical raw training data, recompute residuals with
%      the final dictionary, and fit one KDE, as in the original script.
%   4) CurrentModeOnly:
%      Use only the final mode's normal residuals with the final dictionary.
%
% Important scope note:
%   To remain directly comparable with the two source scripts, each test
%   block uses the normalization parameters of its data-generating mode.
%   Mode IDs are used only for this unchanged preprocessing and for
%   diagnostic per-mode reporting. They never select a dictionary or control
%   limit. All fault decisions use the same final dictionary and threshold.
%
% Output directory:
%   DgCDL_number/results/scheme_a_incremental_global_kde_validation/
%
% Output file names:
%   incremental_global_kde_validation.mat
%   incremental_global_kde_overall_comparison.csv
%   incremental_global_kde_per_mode_comparison.csv
%   incremental_global_kde_stage_history.csv
%   incremental_global_kde_residual_drift.csv
%   incremental_global_kde_storage.csv
%   incremental_global_kde_grid_sensitivity.csv
%   incremental_global_kde_overall_metrics.png/.fig
%   dgcdl_incremental_limit_evolution.png/.fig
%   dgcdl_incremental_kde_monitoring.png/.fig
%   dgcdl_incremental_kde_cdf_comparison.png/.fig

clear; clc; close all;
rng(42);

fprintf('========== Scheme A: Incremental Global KDE Validation ==========\n');
fprintf('Dataset: number_data (5 sequential modes)\n\n');

%% 1. Paths and fixed settings
this_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(this_dir);
data_root = fullfile(repo_root, 'number_data');
ablation_file = fullfile(this_dir, 'ablation_results', ...
    'DgCDL_ablation_number_results.mat');
output_dir = fullfile(this_dir, 'results', ...
    'scheme_a_incremental_global_kde_validation');

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

if ~exist(data_root, 'dir')
    error('validate_scheme_a_incremental_global_kde_number:DataNotFound', ...
        'number_data directory not found: %s', data_root);
end

if ~exist(ablation_file, 'file')
    fprintf('Ablation results not found. Running DgCDL_ablation_number.m...\n');
    run(fullfile(this_dir, 'DgCDL_ablation_number.m'));
end

S = load(ablation_file, 'ablation_results');
ablation_results = S.ablation_results;
variants = ablation_results.variants;
model_results = ablation_results.results;
sparsity = ablation_results.params.sparsity;
all_modes = ablation_results.all_modes;
n_variants = numel(variants);

alpha = 0.01;
cdf_grid_size = 512;
method_names = {'IncrementalGlobalKDE', 'PooledStageResidualKDE', ...
    'FinalDictionaryOracle', 'CurrentModeOnly'};
n_methods = numel(method_names);

fprintf('Stage/final dictionaries loaded from:\n  %s\n', ablation_file);
fprintf('Training and test data loaded from:\n  %s\n', data_root);
fprintf('Outputs written to:\n  %s\n', output_dir);
fprintf(['Variants: %d, modes: %d, sparsity: %d, confidence: %.2f%%, ', ...
    'CDF grid: %d points\n\n'], n_variants, all_modes, sparsity, ...
    100 * (1 - alpha), cdf_grid_size);

%% 2. Sequential incremental global KDE update
% The proposed state for each variant consists only of global_grid,
% global_cdf, and cumulative_count. The pooled residual arrays below are a
% validation-only branch and are not required by IncrementalGlobalKDE.
fprintf('--- Phase A: sequential incremental global KDE update ---\n');

global_grids = cell(n_variants, 1);
global_cdfs = cell(n_variants, 1);
cumulative_counts = zeros(n_variants, 1);
incremental_limit_history = zeros(n_variants, all_modes);
current_limit_history = zeros(n_variants, all_modes);
bandwidth_history = zeros(n_variants, all_modes);
omega_history = zeros(n_variants, all_modes);
grid_max_history = zeros(n_variants, all_modes);

pooled_stage_residuals = cell(n_variants, 1);
stage_residuals = cell(n_variants, all_modes);
mu_modes = cell(all_modes, 1);
sigma_modes = cell(all_modes, 1);
n_train_modes = zeros(all_modes, 1);
raw_training_bytes = 0;
normalization_bytes = 0;

for v = 1:n_variants
    pooled_stage_residuals{v} = [];
end

for m = 1:all_modes
    train_file = fullfile(data_root, sprintf('mode%d_train.mat', m));
    [Y_current, mu_modes{m}, sigma_modes{m}] = ...
        load_number_data_with_stats(train_file);

    n_current = size(Y_current, 2);
    n_train_modes(m) = n_current;
    raw_training_bytes = raw_training_bytes + 8 * numel(Y_current);
    normalization_bytes = normalization_bytes + 8 * ...
        (numel(mu_modes{m}) + numel(sigma_modes{m}));

    fprintf('Mode %d: current normal training matrix %dx%d\n', ...
        m, size(Y_current, 1), n_current);

    for v = 1:n_variants
        D_stage = model_results(v).Dictionary_history{m};
        if isempty(D_stage)
            error('Missing stage dictionary for variant %s, mode %d.', ...
                variants{v}, m);
        end

        R_current = compute_spe_batch(D_stage, Y_current, sparsity);
        stage_residuals{v, m} = R_current; % validation only
        pooled_stage_residuals{v} = ...
            [pooled_stage_residuals{v}, R_current]; %#ok<AGROW>

        current_limit_history(v, m) = ...
            compute_kde_limit(R_current, alpha, cdf_grid_size);
        [global_grids{v}, global_cdfs{v}, cumulative_counts(v), ...
            omega_m, bandwidth_m] = update_incremental_global_kde( ...
            global_grids{v}, global_cdfs{v}, cumulative_counts(v), ...
            R_current, cdf_grid_size);

        incremental_limit_history(v, m) = cdf_quantile( ...
            global_grids{v}, global_cdfs{v}, 1 - alpha);
        bandwidth_history(v, m) = bandwidth_m;
        omega_history(v, m) = omega_m;
        grid_max_history(v, m) = global_grids{v}(end);

        fprintf(['  %-12s: omega=%.4f, current limit=%.6f, ', ...
            'global limit=%.6f\n'], variants{v}, omega_m, ...
            current_limit_history(v, m), ...
            incremental_limit_history(v, m));
    end

    clear Y_current R_current
end


incremental_global_limits = incremental_limit_history(:, end);
pooled_stage_limits = zeros(n_variants, 1);
for v = 1:n_variants
    pooled_stage_limits(v) = ...
        compute_kde_limit(pooled_stage_residuals{v}, alpha, cdf_grid_size);
end

% Validation-only grid-resolution sensitivity. This confirms that the
% compact CDF discretization is numerically stable and helps select the
% storage/accuracy tradeoff without changing the proposed recursion.
sensitivity_grid_sizes = [256, 512, 1024, 2048, 4096];
n_grid_settings = numel(sensitivity_grid_sizes);
sensitivity_limits = zeros(n_variants, n_grid_settings);
for g = 1:n_grid_settings
    grid_size_g = sensitivity_grid_sizes(g);
    for v = 1:n_variants
        grid_g = [];
        cdf_g = [];
        count_g = 0;
        for m = 1:all_modes
            [grid_g, cdf_g, count_g] = update_incremental_global_kde( ...
                grid_g, cdf_g, count_g, stage_residuals{v, m}, ...
                grid_size_g);
        end
        sensitivity_limits(v, g) = ...
            cdf_quantile(grid_g, cdf_g, 1 - alpha);
    end
end
reference_grid_index = find(sensitivity_grid_sizes == 2048, 1, 'first');

%% 3. Validation-only final-dictionary oracle and residual drift
% This phase deliberately re-reads historical raw training data. It is used
% only to quantify approximation error and is not part of deployment.
fprintf('\n--- Phase B: validation-only final-dictionary oracle ---\n');

final_dictionary_residuals = cell(n_variants, 1);
final_mode_residuals = cell(n_variants, all_modes);
final_dictionary_oracle_limits = zeros(n_variants, 1);
current_mode_only_limits = zeros(n_variants, 1);

mean_stage_residual = zeros(n_variants, all_modes);
mean_final_residual = zeros(n_variants, all_modes);
q99_stage_residual = zeros(n_variants, all_modes);
q99_final_residual = zeros(n_variants, all_modes);
ks_stage_final = zeros(n_variants, all_modes);

for v = 1:n_variants
    final_dictionary_residuals{v} = [];
end

for m = 1:all_modes
    train_file = fullfile(data_root, sprintf('mode%d_train.mat', m));
    Y_current = load_number_data_with_norm(train_file, ...
        mu_modes{m}, sigma_modes{m});

    for v = 1:n_variants
        R_stage = stage_residuals{v, m};
        D_final = model_results(v).D_final;
        R_final = compute_spe_batch(D_final, Y_current, sparsity);

        final_mode_residuals{v, m} = R_final;
        final_dictionary_residuals{v} = ...
            [final_dictionary_residuals{v}, R_final]; %#ok<AGROW>
        mean_stage_residual(v, m) = mean(R_stage);
        mean_final_residual(v, m) = mean(R_final);
        q99_stage_residual(v, m) = prctile(R_stage, 99);
        q99_final_residual(v, m) = prctile(R_final, 99);
        ks_stage_final(v, m) = two_sample_ks_distance(R_stage, R_final);
    end

    clear Y_current R_final R_stage
end


for v = 1:n_variants
    final_dictionary_oracle_limits(v) = ...
        compute_kde_limit(final_dictionary_residuals{v}, alpha, ...
        cdf_grid_size);
    current_mode_only_limits(v) = ...
        compute_kde_limit(stage_residuals{v, all_modes}, alpha, ...
        cdf_grid_size);
end

%% 4. Load independent test sets using source-compatible preprocessing
fprintf('\n--- Phase C: independent monitoring test ---\n');

Y_test_all = [];
labels_all = [];
test_mode_ids = [];
mode_boundaries = zeros(all_modes, 1);
n_normal_modes = zeros(all_modes, 1);
n_fault_modes = zeros(all_modes, 1);

for m = 1:all_modes
    normal_file = fullfile(data_root, sprintf('mode%d_test_normal.mat', m));
    fault_file = fullfile(data_root, sprintf('mode%d_test_fault.mat', m));

    Y_normal = load_number_data_with_norm(normal_file, ...
        mu_modes{m}, sigma_modes{m});
    Y_fault = load_number_data_with_norm(fault_file, ...
        mu_modes{m}, sigma_modes{m});
    Y_mode = [Y_normal, Y_fault];
    labels_mode = [zeros(1, size(Y_normal, 2)), ...
        ones(1, size(Y_fault, 2))];

    Y_test_all = [Y_test_all, Y_mode]; %#ok<AGROW>
    labels_all = [labels_all, labels_mode]; %#ok<AGROW>
    test_mode_ids = [test_mode_ids, ...
        m * ones(1, size(Y_mode, 2))]; %#ok<AGROW>
    mode_boundaries(m) = size(Y_test_all, 2);
    n_normal_modes(m) = size(Y_normal, 2);
    n_fault_modes(m) = size(Y_fault, 2);

    fprintf('Mode %d: %d normal + %d faulty test samples\n', ...
        m, n_normal_modes(m), n_fault_modes(m));
end

idx_normal = labels_all == 0;
idx_fault = labels_all == 1;

%% 5. Monitor with one final dictionary and one unified limit
control_limits = [incremental_global_limits, pooled_stage_limits, ...
    final_dictionary_oracle_limits, current_mode_only_limits];
FDR_all = zeros(n_variants, n_methods);
FAR_all = zeros(n_variants, n_methods);
R_test_by_variant = cell(n_variants, 1);
alarm_vectors = cell(n_variants, n_methods);
per_mode_fdr = zeros(n_variants, n_methods, all_modes);
per_mode_far = zeros(n_variants, n_methods, all_modes);
sensitivity_fdr = zeros(n_variants, n_grid_settings);
sensitivity_far = zeros(n_variants, n_grid_settings);

for v = 1:n_variants
    D_final = model_results(v).D_final;
    R_test = compute_spe_batch(D_final, Y_test_all, sparsity);
    R_test_by_variant{v} = R_test;

    for method = 1:n_methods
        % One scalar threshold is applied to every sample. test_mode_ids is
        % deliberately absent from this alarm decision.
        alarms = R_test > control_limits(v, method);
        alarm_vectors{v, method} = alarms;
        FDR_all(v, method) = sum(alarms(idx_fault)) / max(sum(idx_fault), 1);
        FAR_all(v, method) = sum(alarms(idx_normal)) / ...
            max(sum(idx_normal), 1);

        for m = 1:all_modes
            mode_mask = test_mode_ids == m;
            mode_normal = mode_mask & idx_normal;
            mode_fault = mode_mask & idx_fault;
            per_mode_fdr(v, method, m) = ...
                sum(alarms(mode_fault)) / max(sum(mode_fault), 1);
            per_mode_far(v, method, m) = ...
                sum(alarms(mode_normal)) / max(sum(mode_normal), 1);
        end

        fprintf('%-12s | %-25s | limit %.6f | FDR %.4f | FAR %.4f\n', ...
            variants{v}, method_names{method}, control_limits(v, method), ...
            FDR_all(v, method), FAR_all(v, method));
    end

    for g = 1:n_grid_settings
        sensitivity_alarms = R_test > sensitivity_limits(v, g);
        sensitivity_fdr(v, g) = sum(sensitivity_alarms(idx_fault)) / ...
            max(sum(idx_fault), 1);
        sensitivity_far(v, g) = sum(sensitivity_alarms(idx_normal)) / ...
            max(sum(idx_normal), 1);
    end
end

%% 6. Build and export validation tables
overall_rows = n_variants * n_methods;
overall_variant = cell(overall_rows, 1);
overall_method = cell(overall_rows, 1);
overall_limit = zeros(overall_rows, 1);
overall_fdr = zeros(overall_rows, 1);
overall_far = zeros(overall_rows, 1);
overall_limit_difference_pct = zeros(overall_rows, 1);

for v = 1:n_variants
    oracle_limit = final_dictionary_oracle_limits(v);
    for method = 1:n_methods
        row = (v - 1) * n_methods + method;
        overall_variant{row} = variants{v};
        overall_method{row} = method_names{method};
        overall_limit(row) = control_limits(v, method);
        overall_fdr(row) = FDR_all(v, method);
        overall_far(row) = FAR_all(v, method);
        overall_limit_difference_pct(row) = 100 * ...
            (control_limits(v, method) - oracle_limit) / ...
            max(oracle_limit, eps);
    end
end

overall_table = table(overall_variant, overall_method, overall_limit, ...
    overall_fdr, overall_far, overall_limit_difference_pct, ...
    'VariableNames', {'Variant', 'Control_Limit_Method', 'Control_Limit', ...
    'FDR', 'FAR', 'Signed_Limit_Difference_to_Final_Oracle_pct'});

per_mode_rows = n_variants * n_methods * all_modes;
pm_variant = cell(per_mode_rows, 1);
pm_method = cell(per_mode_rows, 1);
pm_mode = zeros(per_mode_rows, 1);
pm_limit = zeros(per_mode_rows, 1);
pm_fdr = zeros(per_mode_rows, 1);
pm_far = zeros(per_mode_rows, 1);

for v = 1:n_variants
    for method = 1:n_methods
        for m = 1:all_modes
            row = ((v - 1) * n_methods + method - 1) * all_modes + m;
            pm_variant{row} = variants{v};
            pm_method{row} = method_names{method};
            pm_mode(row) = m;
            pm_limit(row) = control_limits(v, method);
            pm_fdr(row) = per_mode_fdr(v, method, m);
            pm_far(row) = per_mode_far(v, method, m);
        end
    end
end

per_mode_table = table(pm_variant, pm_method, pm_mode, pm_limit, ...
    pm_fdr, pm_far, 'VariableNames', {'Variant', ...
    'Control_Limit_Method', 'Mode', 'Unified_Control_Limit', 'FDR', 'FAR'});

history_rows = n_variants * all_modes;
hist_variant = cell(history_rows, 1);
hist_mode = zeros(history_rows, 1);
hist_n_current = zeros(history_rows, 1);
hist_cumulative_n = zeros(history_rows, 1);
hist_omega = zeros(history_rows, 1);
hist_bandwidth = zeros(history_rows, 1);
hist_current_limit = zeros(history_rows, 1);
hist_global_limit = zeros(history_rows, 1);
hist_grid_max = zeros(history_rows, 1);

for v = 1:n_variants
    cumulative_n = 0;
    for m = 1:all_modes
        row = (v - 1) * all_modes + m;
        cumulative_n = cumulative_n + n_train_modes(m);
        hist_variant{row} = variants{v};
        hist_mode(row) = m;
        hist_n_current(row) = n_train_modes(m);
        hist_cumulative_n(row) = cumulative_n;
        hist_omega(row) = omega_history(v, m);
        hist_bandwidth(row) = bandwidth_history(v, m);
        hist_current_limit(row) = current_limit_history(v, m);
        hist_global_limit(row) = incremental_limit_history(v, m);
        hist_grid_max(row) = grid_max_history(v, m);
    end
end

stage_history_table = table(hist_variant, hist_mode, hist_n_current, ...
    hist_cumulative_n, hist_omega, hist_bandwidth, hist_current_limit, ...
    hist_global_limit, hist_grid_max, 'VariableNames', {'Variant', 'Mode', ...
    'N_Current', 'N_Cumulative', 'Omega_m', 'Current_KDE_Bandwidth', ...
    'Current_Mode_Control_Limit', 'Incremental_Global_Control_Limit', ...
    'CDF_Grid_Max'});

drift_rows = n_variants * all_modes;
drift_variant = cell(drift_rows, 1);
drift_mode = zeros(drift_rows, 1);
drift_mean_stage = zeros(drift_rows, 1);
drift_mean_final = zeros(drift_rows, 1);
drift_q99_stage = zeros(drift_rows, 1);
drift_q99_final = zeros(drift_rows, 1);
drift_q99_change_pct = zeros(drift_rows, 1);
drift_ks = zeros(drift_rows, 1);

for v = 1:n_variants
    for m = 1:all_modes
        row = (v - 1) * all_modes + m;
        drift_variant{row} = variants{v};
        drift_mode(row) = m;
        drift_mean_stage(row) = mean_stage_residual(v, m);
        drift_mean_final(row) = mean_final_residual(v, m);
        drift_q99_stage(row) = q99_stage_residual(v, m);
        drift_q99_final(row) = q99_final_residual(v, m);
        drift_q99_change_pct(row) = 100 * ...
            (q99_final_residual(v, m) - q99_stage_residual(v, m)) / ...
            max(q99_stage_residual(v, m), eps);
        drift_ks(row) = ks_stage_final(v, m);
    end
end

residual_drift_table = table(drift_variant, drift_mode, ...
    drift_mean_stage, drift_mean_final, drift_q99_stage, drift_q99_final, ...
    drift_q99_change_pct, drift_ks, 'VariableNames', {'Variant', 'Mode', ...
    'Mean_Stage_Residual', 'Mean_Final_Residual', 'Q99_Stage_Residual', ...
    'Q99_Final_Residual', 'Q99_Change_pct', 'KS_Distance'});

state_storage_bytes = 8 * (2 * cdf_grid_size + 1);
current_residual_transient_bytes = 8 * max(n_train_modes);
final_dictionary_storage_kb = zeros(n_variants, 1);
total_deployable_storage_kb = zeros(n_variants, 1);
compression_ratio = zeros(n_variants, 1);

for v = 1:n_variants
    final_dictionary_bytes = 8 * numel(model_results(v).D_final);
    final_dictionary_storage_kb(v) = final_dictionary_bytes / 1024;
    total_bytes = state_storage_bytes + normalization_bytes + ...
        final_dictionary_bytes;
    total_deployable_storage_kb(v) = total_bytes / 1024;
    compression_ratio(v) = raw_training_bytes / max(total_bytes, 1);
end

storage_table = table(variants(:), ...
    repmat(raw_training_bytes / 1024^2, n_variants, 1), ...
    repmat(state_storage_bytes / 1024, n_variants, 1), ...
    repmat(current_residual_transient_bytes / 1024, n_variants, 1), ...
    repmat(normalization_bytes / 1024, n_variants, 1), ...
    final_dictionary_storage_kb, total_deployable_storage_kb, ...
    compression_ratio, repmat(cdf_grid_size, n_variants, 1), ...
    'VariableNames', {'Variant', 'Raw_Training_Storage_MB', ...
    'Persistent_CDF_State_KB', 'Peak_Current_Residual_Buffer_KB', ...
    'Normalization_Storage_KB', 'Final_Dictionary_Storage_KB', ...
    'Total_Deployable_Storage_KB', 'Raw_to_Deployable_Compression_Ratio', ...
    'CDF_Grid_Points'});

sensitivity_rows = n_variants * n_grid_settings;
sens_variant = cell(sensitivity_rows, 1);
sens_grid_points = zeros(sensitivity_rows, 1);
sens_state_kb = zeros(sensitivity_rows, 1);
sens_limit = zeros(sensitivity_rows, 1);
sens_limit_difference_pct = zeros(sensitivity_rows, 1);
sens_fdr = zeros(sensitivity_rows, 1);
sens_far = zeros(sensitivity_rows, 1);
for v = 1:n_variants
    for g = 1:n_grid_settings
        row = (v - 1) * n_grid_settings + g;
        sens_variant{row} = variants{v};
        sens_grid_points(row) = sensitivity_grid_sizes(g);
        sens_state_kb(row) = 8 * ...
            (2 * sensitivity_grid_sizes(g) + 1) / 1024;
        sens_limit(row) = sensitivity_limits(v, g);
        sens_limit_difference_pct(row) = 100 * ...
            (sensitivity_limits(v, g) - ...
            sensitivity_limits(v, reference_grid_index)) / ...
            max(sensitivity_limits(v, reference_grid_index), eps);
        sens_fdr(row) = sensitivity_fdr(v, g);
        sens_far(row) = sensitivity_far(v, g);
    end
end

grid_sensitivity_table = table(sens_variant, sens_grid_points, ...
    sens_state_kb, sens_limit, sens_limit_difference_pct, sens_fdr, ...
    sens_far, 'VariableNames', {'Variant', 'CDF_Grid_Points', ...
    'Persistent_CDF_State_KB', 'Incremental_Global_Control_Limit', ...
    'Limit_Difference_to_2048_Point_pct', 'FDR', 'FAR'});

writetable(overall_table, fullfile(output_dir, ...
    'incremental_global_kde_overall_comparison.csv'));
writetable(per_mode_table, fullfile(output_dir, ...
    'incremental_global_kde_per_mode_comparison.csv'));
writetable(stage_history_table, fullfile(output_dir, ...
    'incremental_global_kde_stage_history.csv'));
writetable(residual_drift_table, fullfile(output_dir, ...
    'incremental_global_kde_residual_drift.csv'));
writetable(storage_table, fullfile(output_dir, ...
    'incremental_global_kde_storage.csv'));
writetable(grid_sensitivity_table, fullfile(output_dir, ...
    'incremental_global_kde_grid_sensitivity.csv'));

%% 7. Save numerical results before graphics
validation_results = struct();
validation_results.description = [ ...
    'Scheme A validation: sample-count-weighted incremental global KDE ', ...
    'with one final dictionary and one unified control limit.'];
validation_results.decision_rule = [ ...
    'Every test sample uses R(x; D_final) > J_R_final; mode IDs never ', ...
    'select a dictionary or threshold.'];
validation_results.variants = variants;
validation_results.method_names = method_names;
validation_results.alpha = alpha;
validation_results.cdf_grid_size = cdf_grid_size;
validation_results.global_grids = global_grids;
validation_results.global_cdfs = global_cdfs;
validation_results.omega_history = omega_history;
validation_results.bandwidth_history = bandwidth_history;
validation_results.current_limit_history = current_limit_history;
validation_results.incremental_limit_history = incremental_limit_history;
validation_results.control_limits = control_limits;
validation_results.FDR = FDR_all;
validation_results.FAR = FAR_all;
validation_results.per_mode_fdr = per_mode_fdr;
validation_results.per_mode_far = per_mode_far;
validation_results.R_test_by_variant = R_test_by_variant;
validation_results.labels_all = labels_all;
validation_results.test_mode_ids = test_mode_ids;
validation_results.mode_boundaries = mode_boundaries;
validation_results.overall_table = overall_table;
validation_results.per_mode_table = per_mode_table;
validation_results.stage_history_table = stage_history_table;
validation_results.residual_drift_table = residual_drift_table;
validation_results.storage_table = storage_table;
validation_results.grid_sensitivity_table = grid_sensitivity_table;

save(fullfile(output_dir, 'incremental_global_kde_validation.mat'), ...
    'validation_results');

%% 8. Plot overall method comparison
display_variants = cellfun(@make_display_label, variants, ...
    'UniformOutput', false);
display_methods = {'Incremental global KDE', 'Pooled stage residual KDE', ...
    'Final-dictionary oracle', 'Current mode only'};
method_colors = [0.18 0.45 0.70; 0.90 0.45 0.10; ...
    0.20 0.65 0.40; 0.55 0.30 0.70];

fig_overall = figure('Position', [100 100 1650 540], 'Color', 'w');
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
b1 = bar(control_limits, 'grouped');
apply_bar_colors(b1, method_colors);
set(gca, 'XTickLabel', display_variants, 'TickLabelInterpreter', 'none');
ylabel('Unified Control Limit');
title('KDE Control Limit');
grid on;

nexttile;
b2 = bar(100 * FDR_all, 'grouped');
apply_bar_colors(b2, method_colors);
set(gca, 'XTickLabel', display_variants, 'TickLabelInterpreter', 'none');
ylabel('FDR (%)');
title('Overall Fault Detection Rate');
ylim([0 105]);
grid on;

nexttile;
b3 = bar(100 * FAR_all, 'grouped');
apply_bar_colors(b3, method_colors);
set(gca, 'XTickLabel', display_variants, 'TickLabelInterpreter', 'none');
ylabel('FAR (%)');
title('Overall False Alarm Rate');
legend(display_methods, 'Location', 'best', 'Interpreter', 'none');
ylim([0, max(1.2, 1.15 * max(100 * FAR_all(:)))]);
grid on;

sgtitle('Scheme A Incremental Global KDE Validation on number data', ...
    'FontWeight', 'bold');

savefig(fig_overall, fullfile(output_dir, ...
    'incremental_global_kde_overall_metrics.fig'));
exportgraphics(fig_overall, fullfile(output_dir, ...
    'incremental_global_kde_overall_metrics.png'), 'Resolution', 200);
close(fig_overall);

%% 9. Plot DgCDL incremental limit evolution
v_full = find(strcmp(variants, 'DgCDL'), 1, 'first');
if isempty(v_full)
    v_full = 1;
end

fig_evolution = figure('Position', [100 100 1350 560], 'Color', 'w');
plot(1:all_modes, current_limit_history(v_full, :), '-o', ...
    'LineWidth', 2, 'MarkerSize', 7, 'Color', [0.90 0.45 0.10], ...
    'DisplayName', 'Current-mode KDE limit');
hold on;
plot(1:all_modes, incremental_limit_history(v_full, :), '-s', ...
    'LineWidth', 2, 'MarkerSize', 7, 'Color', [0.18 0.45 0.70], ...
    'DisplayName', 'Incremental global KDE limit');
yline(final_dictionary_oracle_limits(v_full), '--', 'LineWidth', 2, ...
    'Color', [0.20 0.65 0.40], ...
    'DisplayName', 'Final-dictionary oracle limit');
xlabel('Sequential Mode');
ylabel('KDE Control Limit');
title('DgCDL Unified Control-Limit Evolution');
legend('Location', 'best');
grid on;

savefig(fig_evolution, fullfile(output_dir, ...
    'dgcdl_incremental_limit_evolution.fig'));
exportgraphics(fig_evolution, fullfile(output_dir, ...
    'dgcdl_incremental_limit_evolution.png'), 'Resolution', 200);
close(fig_evolution);

%% 10. Plot DgCDL monitoring under proposed and oracle limits
R_test_full = R_test_by_variant{v_full};
fig_monitoring = figure('Position', [80 80 1750 820], 'Color', 'w');
tiledlayout(2, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

plot_monitoring_panel(nexttile, R_test_full, labels_all, mode_boundaries, ...
    incremental_global_limits(v_full), FDR_all(v_full, 1), ...
    FAR_all(v_full, 1), ...
    'Scheme A: incremental global KDE, one final dictionary and limit');

plot_monitoring_panel(nexttile, R_test_full, labels_all, mode_boundaries, ...
    final_dictionary_oracle_limits(v_full), FDR_all(v_full, 3), ...
    FAR_all(v_full, 3), ...
    'Validation oracle: final dictionary on all historical raw data');

sgtitle('DgCDL Monitoring With a Unified Control Limit', ...
    'FontWeight', 'bold');

savefig(fig_monitoring, fullfile(output_dir, ...
    'dgcdl_incremental_kde_monitoring.fig'));
exportgraphics(fig_monitoring, fullfile(output_dir, ...
    'dgcdl_incremental_kde_monitoring.png'), 'Resolution', 200);
close(fig_monitoring);

%% 11. Plot final CDF comparison for DgCDL
common_max = max([global_grids{v_full}(end), ...
    max(pooled_stage_residuals{v_full}), ...
    max(final_dictionary_residuals{v_full})]);
common_grid = linspace(0, common_max, cdf_grid_size);
incremental_cdf_plot = interp1(global_grids{v_full}, ...
    global_cdfs{v_full}, common_grid, 'linear', 'extrap');
incremental_cdf_plot(common_grid < global_grids{v_full}(1)) = 0;
incremental_cdf_plot(common_grid > global_grids{v_full}(end)) = 1;
pooled_stage_cdf_plot = ksdensity(pooled_stage_residuals{v_full}, ...
    common_grid, 'Function', 'cdf');
final_oracle_cdf_plot = ksdensity(final_dictionary_residuals{v_full}, ...
    common_grid, 'Function', 'cdf');

fig_cdf = figure('Position', [100 100 1350 560], 'Color', 'w');
plot(common_grid, incremental_cdf_plot, 'LineWidth', 2.2, ...
    'Color', [0.18 0.45 0.70], 'DisplayName', 'Incremental global CDF');
hold on;
plot(common_grid, pooled_stage_cdf_plot, 'LineWidth', 1.8, ...
    'Color', [0.90 0.45 0.10], 'DisplayName', 'Pooled stage-residual KDE');
plot(common_grid, final_oracle_cdf_plot, 'LineWidth', 1.8, ...
    'Color', [0.20 0.65 0.40], 'DisplayName', 'Final-dictionary oracle KDE');
yline(1 - alpha, 'k--', 'LineWidth', 1.5, ...
    'DisplayName', '99% cumulative probability');
xline(incremental_global_limits(v_full), '--', 'LineWidth', 1.5, ...
    'Color', [0.18 0.45 0.70], 'HandleVisibility', 'off');
xline(final_dictionary_oracle_limits(v_full), '--', 'LineWidth', 1.5, ...
    'Color', [0.20 0.65 0.40], 'HandleVisibility', 'off');
xlabel('SPE Residual');
ylabel('Cumulative Probability');
title('DgCDL Final Residual CDF Comparison');
xlim([0, min(common_max, 1.25 * final_dictionary_oracle_limits(v_full))]);
ylim([0.90, 1.002]);
legend('Location', 'southeast');
grid on;

savefig(fig_cdf, fullfile(output_dir, ...
    'dgcdl_incremental_kde_cdf_comparison.fig'));
exportgraphics(fig_cdf, fullfile(output_dir, ...
    'dgcdl_incremental_kde_cdf_comparison.png'), 'Resolution', 200);
close(fig_cdf);

fprintf('\n========== Incremental Global KDE Validation Finished ==========\n');
fprintf('Saved outputs to:\n  %s\n', output_dir);
fprintf('Overall table: incremental_global_kde_overall_comparison.csv\n');
fprintf('Per-mode table: incremental_global_kde_per_mode_comparison.csv\n');
fprintf('Stage history: incremental_global_kde_stage_history.csv\n');
fprintf('Residual drift: incremental_global_kde_residual_drift.csv\n');
fprintf('Storage table: incremental_global_kde_storage.csv\n');
fprintf('Grid sensitivity: incremental_global_kde_grid_sensitivity.csv\n');
fprintf('MAT results: incremental_global_kde_validation.mat\n');

%% ==================== Local helper functions ====================
function [new_grid, new_cdf, new_count, omega, bandwidth] = ...
        update_incremental_global_kde(old_grid, old_cdf, old_count, ...
        current_residuals, grid_size)
    current_residuals = current_residuals(isfinite(current_residuals));
    if isempty(current_residuals)
        error('Current residual vector is empty.');
    end

    [~, ~, bandwidth] = ksdensity(current_residuals);
    bandwidth = max(bandwidth, eps(max(abs(current_residuals)) + 1));
    current_grid_max = max(current_residuals) + 6 * bandwidth;

    if isempty(old_grid)
        grid_max = max(current_grid_max, eps);
    else
        grid_max = max(old_grid(end), current_grid_max);
    end
    new_grid = linspace(0, grid_max, grid_size);
    current_cdf = ksdensity(current_residuals, new_grid, ...
        'Function', 'cdf', 'Bandwidth', bandwidth);

    n_current = numel(current_residuals);
    new_count = old_count + n_current;
    omega = n_current / new_count;

    if isempty(old_grid)
        new_cdf = current_cdf;
    else
        interpolated_old_cdf = interp1(old_grid, old_cdf, new_grid, ...
            'linear', 'extrap');
        interpolated_old_cdf(new_grid < old_grid(1)) = 0;
        interpolated_old_cdf(new_grid > old_grid(end)) = 1;
        new_cdf = (1 - omega) * interpolated_old_cdf + ...
            omega * current_cdf;
    end

    new_cdf = min(max(new_cdf, 0), 1);
    new_cdf = cummax(new_cdf);
    if new_cdf(end) > 0
        new_cdf = new_cdf / new_cdf(end);
    end
end

function q = cdf_quantile(grid, cdf_values, probability)
    idx = find(cdf_values >= probability, 1, 'first');
    if isempty(idx)
        q = grid(end);
    elseif idx == 1
        q = grid(1);
    else
        f1 = cdf_values(idx - 1);
        f2 = cdf_values(idx);
        x1 = grid(idx - 1);
        x2 = grid(idx);
        if f2 <= f1
            q = x2;
        else
            q = x1 + (probability - f1) * (x2 - x1) / (f2 - f1);
        end
    end
end

function [Y, mu, sigma] = load_number_data_with_stats(mat_path)
    S = load(mat_path);
    fields = fieldnames(S);
    X = S.(fields{1});
    if size(X, 1) > size(X, 2)
        X = X.';
    end
    mu = mean(X, 2);
    sigma = std(X, 0, 2);
    sigma(sigma < 1e-8) = 1e-8;
    Y = (X - mu) ./ sigma;
end

function Y = load_number_data_with_norm(mat_path, mu, sigma)
    S = load(mat_path);
    fields = fieldnames(S);
    X = S.(fields{1});
    if size(X, 1) > size(X, 2)
        X = X.';
    end
    Y = (X - mu) ./ sigma;
end

function R = compute_spe_batch(D, Y, sparsity)
    R = zeros(1, size(Y, 2));
    for i = 1:size(Y, 2)
        x = omp_simple(D, Y(:, i), sparsity);
        R(i) = norm(Y(:, i) - D * x, 2)^2;
    end
end

function limit = compute_kde_limit(R, alpha, grid_size)
    R = R(isfinite(R));
    if isempty(R)
        error('Cannot compute a control limit from an empty residual vector.');
    end
    if max(R) - min(R) < eps(max(abs(R)) + 1)
        limit = R(1);
        return;
    end
    [~, ~, bandwidth] = ksdensity(R);
    bandwidth = max(bandwidth, eps(max(abs(R)) + 1));
    xi = linspace(0, max(R) + 6 * bandwidth, grid_size);
    F = ksdensity(R, xi, 'Function', 'cdf', ...
        'Bandwidth', bandwidth);
    F = F / max(F(end), eps);
    limit = cdf_quantile(xi, F, 1 - alpha);
end

function d = two_sample_ks_distance(a, b)
    a = a(isfinite(a));
    b = b(isfinite(b));
    if isempty(a) || isempty(b)
        d = NaN;
        return;
    end
    grid_values = unique([a(:); b(:)]);
    Fa = arrayfun(@(z) sum(a <= z) / numel(a), grid_values);
    Fb = arrayfun(@(z) sum(b <= z) / numel(b), grid_values);
    d = max(abs(Fa - Fb));
end

function x = omp_simple(D, y, sparsity)
    K = size(D, 2);
    x = zeros(K, 1);
    residual = y;
    selected = [];
    for step = 1:sparsity
        projection = D' * residual;
        [~, atom_idx] = max(abs(projection));
        if ismember(atom_idx, selected)
            break;
        end
        selected = [selected, atom_idx]; %#ok<AGROW>
        D_selected = D(:, selected);
        coefficients = D_selected \ y;
        residual = y - D_selected * coefficients;
    end
    if ~isempty(selected)
        x(selected) = coefficients;
    end
end

function apply_bar_colors(bar_handles, colors)
    for i = 1:numel(bar_handles)
        bar_handles(i).FaceColor = colors(i, :);
    end
end

function label = make_display_label(raw_label)
    label = strrep(raw_label, '_{', ' ');
    label = strrep(label, '}', '');
end

function plot_monitoring_panel(ax, R_test, labels, mode_boundaries, ...
        control_limit, FDR, FAR, panel_title)
    axes(ax); %#ok<LAXES>
    xs = 1:numel(R_test);
    p_stat = plot(xs, R_test, 'LineWidth', 1.0, ...
        'Color', [0.18 0.45 0.70], 'DisplayName', 'SPE');
    hold on;
    y_limits = ylim;
    p_fault = gobjects(1);
    for mode = 1:numel(mode_boundaries)
        if mode == 1
            mode_start = 1;
        else
            mode_start = mode_boundaries(mode - 1) + 1;
        end
        mode_end = mode_boundaries(mode);
        local_fault_start = find(labels(mode_start:mode_end) == 1, ...
            1, 'first');
        if ~isempty(local_fault_start)
            fault_start = mode_start + local_fault_start - 1;
            p_fault = patch([fault_start mode_end mode_end fault_start], ...
                [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                [1.00 0.84 0.74], 'FaceAlpha', 0.30, ...
                'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
        end
    end
    p_limit = yline(control_limit, '--', 'LineWidth', 1.8, ...
        'Color', [0.90 0.10 0.20], 'DisplayName', 'Unified Control Limit');
    p_boundary = gobjects(1);
    for mode = 1:numel(mode_boundaries) - 1
        p_boundary = xline(mode_boundaries(mode), '--', 'LineWidth', 1.1, ...
            'Color', [0.95 0.65 0.05], 'DisplayName', 'Mode Boundary');
    end
    xlabel('Samples');
    ylabel('SPE');
    title(sprintf('%s | Limit=%.4f, FDR=%.2f%%, FAR=%.2f%%', ...
        panel_title, control_limit, 100 * FDR, 100 * FAR), ...
        'Interpreter', 'none');
    grid off;
    legend_handles = [p_stat, p_limit];
    if isgraphics(p_fault)
        legend_handles = [legend_handles, p_fault]; %#ok<AGROW>
    end
    if isgraphics(p_boundary)
        legend_handles = [legend_handles, p_boundary]; %#ok<AGROW>
    end
    legend(legend_handles, 'Location', 'northeast');
end
