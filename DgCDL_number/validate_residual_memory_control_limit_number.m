% VALIDATE_RESIDUAL_MEMORY_CONTROL_LIMIT_NUMBER
% Purpose:
%   Validate the lightweight residual-memory control-limit strategy discussed
%   for DgCDL on the five-mode number_data dataset. At mode m, the proposed
%   strategy computes one scalar SPE residual per current-mode training sample
%   with the stage dictionary D^{(m)}, stores only those scalar residuals, and
%   incrementally recalculates a unified KDE control limit. Historical raw
%   training samples are not used by the proposed branch after their mode has
%   been processed.
%
% Inputs and where they are loaded from:
%   1) Stage dictionaries, final dictionaries, variant names, and sparsity:
%      DgCDL_number/ablation_results/DgCDL_ablation_number_results.mat
%      This file is produced by DgCDL_number/DgCDL_ablation_number.m. If it is
%      missing, this script runs DgCDL_ablation_number.m first.
%   2) Current-mode normal training data:
%      number_data/mode1_train.mat ... number_data/mode5_train.mat
%   3) Normal and faulty test data:
%      number_data/mode1_test_normal.mat ... mode5_test_normal.mat
%      number_data/mode1_test_fault.mat  ... mode5_test_fault.mat
%
% Validation methods:
%   1) ResidualMemory: proposed method. Pool scalar residuals computed when
%      each mode arrives, using that mode's stage dictionary.
%   2) FinalDictionaryOracle: original offline method. Re-read all historical
%      raw training samples and recompute their residuals with the final
%      dictionary. This branch is used only as an oracle for validation.
%   3) CurrentModeOnly: use only the final mode's normal training residuals.
%
% Outputs and where they are written:
%   Output directory:
%      DgCDL_number/results/control_limit_validation/
%   Files:
%      residual_memory_control_validation.mat
%      control_limit_comparison.csv
%      per_mode_monitoring_comparison.csv
%      residual_distribution_consistency.csv
%      control_limit_method_comparison.png/.fig
%      dgcdl_residual_memory_vs_oracle_monitoring.png/.fig
%      dgcdl_residual_consistency.png/.fig
%
% Interpretation:
%   ResidualMemory is storage-efficient but is not algebraically identical to
%   FinalDictionaryOracle because historical residuals were produced by
%   different stage dictionaries. The distribution-consistency outputs and
%   final FDR/FAR comparison quantify whether this approximation is acceptable.
%
% 中文说明：
%   目的：
%     在五模态 number_data 数据集上验证针对 DgCDL 的轻量级残差记忆控制限策略。
%     在第 m 个模态到达时,所提策略使用该模态的阶段字典 D^{(m)} 对当前模态的每个
%     训练样本计算一个标量 SPE 残差,仅存储这些标量残差,并增量式地重新计算统一的
%     KDE 控制限。所提分支在其模态处理完成后不再使用历史原始训练样本。
%
%   输入及其加载位置：
%     1) 阶段字典、最终字典、变体名称与稀疏度：
%        DgCDL_number/ablation_results/DgCDL_ablation_number_results.mat
%        该文件由 DgCDL_number/DgCDL_ablation_number.m 生成;若文件缺失,
%        本脚本会先运行 DgCDL_ablation_number.m。
%     2) 当前模态的正常训练数据：
%        number_data/mode1_train.mat ... number_data/mode5_train.mat
%     3) 正常与故障测试数据：
%        number_data/mode1_test_normal.mat ... mode5_test_normal.mat
%        number_data/mode1_test_fault.mat  ... mode5_test_fault.mat
%
%   验证方法：
%     1) ResidualMemory(残差记忆)：所提方法。在每个模态到达时,使用该模态的
%        阶段字典计算标量残差并汇总。
%     2) FinalDictionaryOracle(最终字典基准)：原始离线方法。重新读取所有历史
%        原始训练样本,并用最终字典重新计算其残差。该分支仅作为验证用的基准。
%     3) CurrentModeOnly(仅当前模态)：仅使用最后一个模态的正常训练残差。
%
%   输出及其写入位置：
%     输出目录：
%       DgCDL_number/results/control_limit_validation/
%     文件：
%       residual_memory_control_validation.mat
%       control_limit_comparison.csv
%       per_mode_monitoring_comparison.csv
%       residual_distribution_consistency.csv
%       control_limit_method_comparison.png/.fig
%       dgcdl_residual_memory_vs_oracle_monitoring.png/.fig
%       dgcdl_residual_consistency.png/.fig
%
%   解释：
%     ResidualMemory 存储开销低,但由于历史残差由不同的阶段字典产生,
%     它与 FinalDictionaryOracle 在代数上并不完全一致。分布一致性输出与最终的
%     FDR/FAR 对比用于量化这种近似是否可接受。

clear; clc; close all;
rng(42);

fprintf('========== Residual-Memory Control-Limit Validation ==========' );
fprintf('\nDataset: number_data (5 sequential modes)\n\n');

%% 1. Paths and fixed settings (路径与固定设置)
this_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(this_dir);
data_root = fullfile(repo_root, 'number_data');
ablation_file = fullfile(this_dir, 'ablation_results', ...
    'DgCDL_ablation_number_results.mat');
output_dir = fullfile(this_dir, 'results', 'control_limit_validation');

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

if ~exist(data_root, 'dir')
    error('validate_residual_memory_control_limit_number:DataNotFound', ...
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
method_names = {'ResidualMemory', 'FinalDictionaryOracle', 'CurrentModeOnly'};
n_methods = numel(method_names);

fprintf('Loaded stage dictionaries from:\n  %s\n', ablation_file);
fprintf('Raw data directory:\n  %s\n', data_root);
fprintf('Output directory:\n  %s\n', output_dir);
fprintf('Variants: %d, modes: %d, sparsity: %d, alpha: %.4f\n\n', ...
    n_variants, all_modes, sparsity, alpha);

%% 2. Simulate sequential residual-memory construction (模拟序贯残差记忆构建)
% 中文说明：本节只加载当前模态的原始数据;在保留标量残差与紧凑的归一化统计量之后,
% 加载下一模态前会清除 Y_current。
% Only the current mode's raw data is loaded in this section. After scalar
% residuals and compact normalization statistics are retained, Y_current is
% cleared before the next mode is loaded.
fprintf('--- Phase A: sequential scalar residual-memory construction ---\n');

residual_memory = cell(n_variants, 1);
stage_residuals = cell(n_variants, all_modes);
limit_history = zeros(n_variants, all_modes);
mu_modes = cell(all_modes, 1);
sigma_modes = cell(all_modes, 1);
n_train_modes = zeros(all_modes, 1);
raw_training_bytes = 0;

for v = 1:n_variants
    residual_memory{v} = [];
end

for m = 1:all_modes
    train_file = fullfile(data_root, sprintf('mode%d_train.mat', m));
    [Y_current, mu_modes{m}, sigma_modes{m}] = ...
        load_number_data_with_stats(train_file);

    n_train_modes(m) = size(Y_current, 2);
    raw_training_bytes = raw_training_bytes + 8 * numel(Y_current);
    fprintf('Mode %d: loaded %dx%d current-mode training matrix\n', ...
        m, size(Y_current, 1), size(Y_current, 2));

    for v = 1:n_variants
        D_stage = model_results(v).Dictionary_history{m};
        if isempty(D_stage)
            error('Missing stage dictionary for variant %s, mode %d.', ...
                variants{v}, m);
        end

        R_stage = compute_spe_batch(D_stage, Y_current, sparsity);
        stage_residuals{v, m} = R_stage;
        residual_memory{v} = [residual_memory{v}, R_stage]; %#ok<AGROW>
        limit_history(v, m) = compute_kde_limit(residual_memory{v}, alpha);

        fprintf('  %-12s: retained %d scalars, cumulative limit = %.6f\n', ...
            variants{v}, numel(R_stage), limit_history(v, m));
    end

    clear Y_current
end

residual_memory_bytes = 8 * sum(n_train_modes);
compression_ratio = raw_training_bytes / max(residual_memory_bytes, 1);

fprintf('\n原始训练数据存储量估计：%.3f MB\n', ...
    raw_training_bytes / 1024^2);
fprintf('标量残差记忆存储量估计：%.3f KB\n', ...
    residual_memory_bytes / 1024);
fprintf('估计压缩比：%.2fx\n\n', compression_ratio);

%% 3. Compute final-dictionary offline oracle and residual consistency (计算最终字典离线基准与残差一致性)
% 中文说明：本节故意重新读取历史原始训练数据,仅用于评估所提近似方案;
% 它不属于可部署的残差记忆控制限算法的一部分。
% This section deliberately re-reads historical raw training data only to
% evaluate the proposed approximation. It is not part of the deployable
% residual-memory control-limit algorithm.
fprintf('--- Phase B: validation-only final-dictionary oracle ---\n');

oracle_residuals = cell(n_variants, 1);
consistency_rows = n_variants * all_modes;
consistency_variant = cell(consistency_rows, 1);
consistency_mode = zeros(consistency_rows, 1);
consistency_n = zeros(consistency_rows, 1);
mean_stage_col = zeros(consistency_rows, 1);
mean_final_col = zeros(consistency_rows, 1);
relative_mean_change_pct = zeros(consistency_rows, 1);
q99_stage_col = zeros(consistency_rows, 1);
q99_final_col = zeros(consistency_rows, 1);
relative_q99_change_pct = zeros(consistency_rows, 1);
ks_distance_col = zeros(consistency_rows, 1);

for v = 1:n_variants
    oracle_residuals{v} = [];
end

for m = 1:all_modes
    train_file = fullfile(data_root, sprintf('mode%d_train.mat', m));
    Y_current = load_number_data_with_norm(train_file, ...
        mu_modes{m}, sigma_modes{m});

    for v = 1:n_variants
        D_final = model_results(v).D_final;
        R_final = compute_spe_batch(D_final, Y_current, sparsity);
        oracle_residuals{v} = [oracle_residuals{v}, R_final]; %#ok<AGROW>

        R_stage = stage_residuals{v, m};
        row = (v - 1) * all_modes + m;
        consistency_variant{row} = variants{v};
        consistency_mode(row) = m;
        consistency_n(row) = numel(R_stage);
        mean_stage_col(row) = mean(R_stage);
        mean_final_col(row) = mean(R_final);
        relative_mean_change_pct(row) = 100 * ...
            (mean(R_final) - mean(R_stage)) / max(mean(R_stage), eps);
        q99_stage_col(row) = prctile(R_stage, 99);
        q99_final_col(row) = prctile(R_final, 99);
        relative_q99_change_pct(row) = 100 * ...
            (q99_final_col(row) - q99_stage_col(row)) / ...
            max(q99_stage_col(row), eps);
        ks_distance_col(row) = two_sample_ks_distance(R_stage, R_final);
    end

    clear Y_current
end


consistency_table = table(consistency_variant, consistency_mode, ...
    consistency_n, mean_stage_col, mean_final_col, ...
    relative_mean_change_pct, q99_stage_col, q99_final_col, ...
    relative_q99_change_pct, ks_distance_col, ...
    'VariableNames', {'Variant', 'Mode', 'N', 'Mean_Stage', 'Mean_Final', ...
    'Relative_Mean_Change_pct', 'Q99_Stage', 'Q99_Final', ...
    'Relative_Q99_Change_pct', 'KS_Distance'});

writetable(consistency_table, fullfile(output_dir, ...
    'residual_distribution_consistency.csv'));

%% 4. Load independent test sets with per-mode training normalization (加载独立测试集,按模态训练归一化)
fprintf('\n--- Phase C: final monitoring under three control-limit methods ---\n');

Y_test_all = [];
labels_all = [];
test_mode_ids = [];
mode_boundaries = zeros(all_modes, 1);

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
    test_mode_ids = [test_mode_ids, m * ones(1, size(Y_mode, 2))]; %#ok<AGROW>
    mode_boundaries(m) = size(Y_test_all, 2);

    fprintf('Mode %d test: %d normal + %d fault\n', ...
        m, size(Y_normal, 2), size(Y_fault, 2));
end

idx_normal = labels_all == 0;
idx_fault = labels_all == 1;

control_limits = zeros(n_variants, n_methods);
FDR_all = zeros(n_variants, n_methods);
FAR_all = zeros(n_variants, n_methods);
R_test_by_variant = cell(n_variants, 1);

per_mode_rows = n_variants * n_methods * all_modes;
pm_variant = cell(per_mode_rows, 1);
pm_method = cell(per_mode_rows, 1);
pm_mode = zeros(per_mode_rows, 1);
pm_fdr = zeros(per_mode_rows, 1);
pm_far = zeros(per_mode_rows, 1);

for v = 1:n_variants
    control_limits(v, 1) = compute_kde_limit(residual_memory{v}, alpha);
    control_limits(v, 2) = compute_kde_limit(oracle_residuals{v}, alpha);
    control_limits(v, 3) = compute_kde_limit(stage_residuals{v, all_modes}, alpha);

    D_final = model_results(v).D_final;
    R_test = compute_spe_batch(D_final, Y_test_all, sparsity);
    R_test_by_variant{v} = R_test;

    for method = 1:n_methods
        alarms = R_test > control_limits(v, method);
        FDR_all(v, method) = sum(alarms(idx_fault)) / max(sum(idx_fault), 1);
        FAR_all(v, method) = sum(alarms(idx_normal)) / max(sum(idx_normal), 1);

        fprintf('%-12s | %-21s | limit %.6f | FDR %.4f | FAR %.4f\n', ...
            variants{v}, method_names{method}, control_limits(v, method), ...
            FDR_all(v, method), FAR_all(v, method));

        for m = 1:all_modes
            row = ((v - 1) * n_methods + (method - 1)) * all_modes + m;
            mode_mask = test_mode_ids == m;
            mode_normal = mode_mask & idx_normal;
            mode_fault = mode_mask & idx_fault;

            pm_variant{row} = variants{v};
            pm_method{row} = method_names{method};
            pm_mode(row) = m;
            pm_fdr(row) = sum(alarms(mode_fault)) / max(sum(mode_fault), 1);
            pm_far(row) = sum(alarms(mode_normal)) / max(sum(mode_normal), 1);
        end
    end
end

%% 5. Export validation tables (导出验证表格)
comparison_rows = n_variants * n_methods;
cmp_variant = cell(comparison_rows, 1);
cmp_method = cell(comparison_rows, 1);
cmp_limit = zeros(comparison_rows, 1);
cmp_fdr = zeros(comparison_rows, 1);
cmp_far = zeros(comparison_rows, 1);
cmp_limit_diff_pct = zeros(comparison_rows, 1);
cmp_raw_mb = repmat(raw_training_bytes / 1024^2, comparison_rows, 1);
cmp_residual_kb = repmat(residual_memory_bytes / 1024, comparison_rows, 1);
cmp_compression = repmat(compression_ratio, comparison_rows, 1);

for v = 1:n_variants
    oracle_limit = control_limits(v, 2);
    for method = 1:n_methods
        row = (v - 1) * n_methods + method;
        cmp_variant{row} = variants{v};
        cmp_method{row} = method_names{method};
        cmp_limit(row) = control_limits(v, method);
        cmp_fdr(row) = FDR_all(v, method);
        cmp_far(row) = FAR_all(v, method);
        cmp_limit_diff_pct(row) = 100 * ...
            abs(control_limits(v, method) - oracle_limit) / max(oracle_limit, eps);
    end
end

comparison_table = table(cmp_variant, cmp_method, cmp_limit, cmp_fdr, ...
    cmp_far, cmp_limit_diff_pct, cmp_raw_mb, cmp_residual_kb, ...
    cmp_compression, ...
    'VariableNames', {'Variant', 'Control_Method', 'Control_Limit', ...
    'FDR', 'FAR', 'Limit_Difference_to_Oracle_pct', ...
    'Raw_Training_Storage_MB', 'Residual_Memory_Storage_KB', ...
    'Compression_Ratio'});

per_mode_table = table(pm_variant, pm_method, pm_mode, pm_fdr, pm_far, ...
    'VariableNames', {'Variant', 'Control_Method', 'Mode', 'FDR', 'FAR'});

writetable(comparison_table, fullfile(output_dir, ...
    'control_limit_comparison.csv'));
writetable(per_mode_table, fullfile(output_dir, ...
    'per_mode_monitoring_comparison.csv'));

%% 6. Plot method-level control limit, FDR, and FAR comparisons (绘制方法级控制限、FDR 与 FAR 对比图)
method_colors = [0.23 0.00 0.60; 0.93 0.20 0.33; 0.15 0.55 0.35];

fig_summary = figure('Position', [100 100 1650 520], 'Color', 'w');
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
b1 = bar(control_limits, 'grouped');
apply_bar_colors(b1, method_colors);
set(gca, 'XTickLabel', variants, 'TickLabelInterpreter', 'none');
ylabel('Control Limit');
title('KDE Control Limits');
legend(method_names, 'Location', 'best', 'Interpreter', 'none');
grid on;

nexttile;
b2 = bar(100 * FDR_all, 'grouped');
apply_bar_colors(b2, method_colors);
set(gca, 'XTickLabel', variants, 'TickLabelInterpreter', 'none');
ylabel('FDR (%)');
title('Overall Fault Detection Rate');
ylim([0 105]);
grid on;

nexttile;
b3 = bar(100 * FAR_all, 'grouped');
apply_bar_colors(b3, method_colors);
set(gca, 'XTickLabel', variants, 'TickLabelInterpreter', 'none');
ylabel('FAR (%)');
title('Overall False Alarm Rate');
grid on;

sgtitle('Residual-Memory Control-Limit Validation on number\_data', ...
    'Interpreter', 'tex', 'FontWeight', 'bold');

savefig(fig_summary, fullfile(output_dir, ...
    'control_limit_method_comparison.fig'));
exportgraphics(fig_summary, fullfile(output_dir, ...
    'control_limit_method_comparison.png'), 'Resolution', 200);

%% 7. Plot full DgCDL monitoring: proposed method versus oracle (绘制 DgCDL 完整监控图：所提方法与基准对比)
v_full = find(strcmp(variants, 'DgCDL'), 1, 'first');
if isempty(v_full)
    v_full = 1;
end

R_test_full = R_test_by_variant{v_full};
fig_monitoring = figure('Position', [80 80 1750 820], 'Color', 'w');
tiledlayout(2, 1, 'Padding', 'compact', 'TileSpacing', 'compact');

plot_monitoring_panel(nexttile, R_test_full, labels_all, mode_boundaries, ...
    control_limits(v_full, 1), FDR_all(v_full, 1), FAR_all(v_full, 1), ...
    'ResidualMemory: stage-conditioned scalar residuals');

plot_monitoring_panel(nexttile, R_test_full, labels_all, mode_boundaries, ...
    control_limits(v_full, 2), FDR_all(v_full, 2), FAR_all(v_full, 2), ...
    'FinalDictionaryOracle: final dictionary on all raw training data');

sgtitle('DgCDL Monitoring Under Proposed and Oracle Control Limits', ...
    'FontWeight', 'bold');

savefig(fig_monitoring, fullfile(output_dir, ...
    'dgcdl_residual_memory_vs_oracle_monitoring.fig'));
exportgraphics(fig_monitoring, fullfile(output_dir, ...
    'dgcdl_residual_memory_vs_oracle_monitoring.png'), 'Resolution', 200);

%% 8. Plot full DgCDL residual-distribution consistency (绘制 DgCDL 完整残差分布一致性图)
full_rows = strcmp(consistency_table.Variant, variants{v_full});
full_table = consistency_table(full_rows, :);

fig_consistency = figure('Position', [100 100 1450 520], 'Color', 'w');
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
bar(full_table.Mode, [full_table.Mean_Stage, full_table.Mean_Final], 'grouped');
xlabel('Mode');
ylabel('Mean SPE');
title('Mean Residual');
legend({'Stage dictionary', 'Final dictionary'}, 'Location', 'best');
grid on;

nexttile;
bar(full_table.Mode, [full_table.Q99_Stage, full_table.Q99_Final], 'grouped');
xlabel('Mode');
ylabel('99th Percentile of SPE');
title('Upper-Tail Residual');
legend({'Stage dictionary', 'Final dictionary'}, 'Location', 'best');
grid on;

nexttile;
bar(full_table.Mode, full_table.KS_Distance, 0.6, ...
    'FaceColor', [0.23 0.00 0.60]);
xlabel('Mode');
ylabel('KS Distance');
title('Stage vs Final Residual Distribution');
grid on;

sgtitle('DgCDL Historical Residual-Distribution Consistency', ...
    'FontWeight', 'bold');

savefig(fig_consistency, fullfile(output_dir, ...
    'dgcdl_residual_consistency.fig'));
exportgraphics(fig_consistency, fullfile(output_dir, ...
    'dgcdl_residual_consistency.png'), 'Resolution', 200);

%% 9. Save complete MATLAB validation state (保存完整的 MATLAB 验证状态)
validation_results = struct();
validation_results.description = [ ...
    'Validation of scalar residual-memory KDE control limits against ', ...
    'a final-dictionary all-history oracle on number_data.'];
validation_results.variants = variants;
validation_results.method_names = method_names;
validation_results.alpha = alpha;
validation_results.sparsity = sparsity;
validation_results.residual_memory = residual_memory;
validation_results.stage_residuals = stage_residuals;
validation_results.oracle_residuals = oracle_residuals;
validation_results.limit_history = limit_history;
validation_results.control_limits = control_limits;
validation_results.FDR = FDR_all;
validation_results.FAR = FAR_all;
validation_results.R_test_by_variant = R_test_by_variant;
validation_results.labels_all = labels_all;
validation_results.test_mode_ids = test_mode_ids;
validation_results.mode_boundaries = mode_boundaries;
validation_results.raw_training_bytes = raw_training_bytes;
validation_results.residual_memory_bytes = residual_memory_bytes;
validation_results.compression_ratio = compression_ratio;
validation_results.comparison_table = comparison_table;
validation_results.per_mode_table = per_mode_table;
validation_results.consistency_table = consistency_table;

save(fullfile(output_dir, 'residual_memory_control_validation.mat'), ...
    'validation_results');

fprintf('\n========== Validation Finished ==========' );
fprintf('\nSaved outputs to:\n  %s\n', output_dir);
fprintf('Main table: control_limit_comparison.csv\n');
fprintf('Per-mode table: per_mode_monitoring_comparison.csv\n');
fprintf('Consistency table: residual_distribution_consistency.csv\n');
fprintf('MAT results: residual_memory_control_validation.mat\n');
fprintf('Figures: control_limit_method_comparison, ');
fprintf('dgcdl_residual_memory_vs_oracle_monitoring, ');
fprintf('dgcdl_residual_consistency\n');

%% ==================== Local helper functions (本地辅助函数) ====================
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

function limit = compute_kde_limit(R, alpha)
    R = R(isfinite(R));
    if isempty(R)
        error('Cannot compute a control limit from an empty residual vector.');
    end

    if max(R) - min(R) < eps(max(abs(R)) + 1)
        limit = R(1);
        return;
    end

    [F, xi] = ksdensity(R, 'Function', 'cdf');
    idx = find(F >= 1 - alpha, 1, 'first');
    if isempty(idx)
        limit = xi(end);
    else
        limit = xi(idx);
    end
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

function plot_monitoring_panel(ax, R_test, labels, mode_boundaries, ...
        control_limit, FDR, FAR, panel_title)
    axes(ax); %#ok<LAXES>
    xs = 1:numel(R_test);
    p_stat = plot(xs, R_test, 'LineWidth', 1.0, ...
        'Color', [0.23 0.00 0.60], 'DisplayName', 'SPE');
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
        local_fault_start = find(labels(mode_start:mode_end) == 1, 1, 'first');
        if ~isempty(local_fault_start)
            fault_start = mode_start + local_fault_start - 1;
            p_fault = patch([fault_start mode_end mode_end fault_start], ...
                [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                [1.00 0.84 0.74], 'FaceAlpha', 0.35, ...
                'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
        end
    end

    p_limit = yline(control_limit, '--', 'LineWidth', 1.8, ...
        'Color', [1.00 0.00 0.33], 'DisplayName', 'Control Limit');

    p_boundary = gobjects(1);
    for mode = 1:numel(mode_boundaries) - 1
        p_boundary = xline(mode_boundaries(mode), '--', 'LineWidth', 1.2, ...
            'Color', [1.00 0.74 0.00], 'DisplayName', 'Mode Boundary');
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
