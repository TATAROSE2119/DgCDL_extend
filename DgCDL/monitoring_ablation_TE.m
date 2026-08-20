% DgCDL Ablation Monitoring on TE Dataset
% Monitors all 4 ablation variants on TE fault data (M1-M4, 21 faults)
%
% Variants:
%   1. DgCDL      - Full method (AAR + PSP)
%   2. w/o_AAR   - Without Adaptive Atom Replacement
%   3. w/o_PSP   - Without Principal Subspace Preservation
%   4. w/o_Both  - Without both mechanisms

clear; clc; close all;
rng(42);

% Global font settings (matching EaLDL_TE style)
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontWeight', 'bold');
set(0, 'DefaultTextFontSize', 18);

fprintf('========== DgCDL Ablation Monitoring on TE Dataset ==========\n');

%% 1. Load ablation results
this_dir = fileparts(mfilename('fullpath'));
results_dir = fullfile(this_dir, 'ablation_results');

ablation_file = fullfile(results_dir, 'DgCDL_ablation_results.mat');
if ~exist(ablation_file, 'file')
    fprintf('Ablation results not found. Running DgCDL_ablation_TE.m...\n');
    run(fullfile(this_dir, 'DgCDL_ablation_TE.m'));
end

load(ablation_file, 'ablation_results');
fprintf('Loaded ablation results from: %s\n', ablation_file);

variants = ablation_results.variants;
results = ablation_results.results;
params = ablation_results.params;
mu_all = ablation_results.mu_all;
sigma_all = ablation_results.sigma_all;

n_variants = numel(variants);
sparsity = params.sparsity;

%% 2. Locate TE_data directory
te_root = fullfile(fileparts(this_dir), 'TE_data');
if ~exist(te_root, 'dir')
    cwd = pwd;
    te_root = '';
    for up = 0:4
        base = cwd;
        for k = 1:up
            base = fileparts(base);
        end
        candidate = fullfile(base, 'TE_data');
        if exist(candidate, 'dir')
            te_root = candidate;
            break;
        end
    end
end

if isempty(te_root) || ~exist(te_root, 'dir')
    error('TE_data directory not found.');
end
fprintf('TE_data root: %s\n', te_root);

%% 3. Monitoring parameters
long_len_train = 2000;
n_normal_per_mode = 200;
n_fault_per_mode = 1000;
n_faults = 21;
all_modes = 3;  % M1, M2, M3
alpha = 0.01;   % 99% control limit

modes_str = {'M1', 'M2', 'M3'};

%% 4. Load training data for control limit estimation
fprintf('\n4. Loading training data for control limit estimation...\n');

Y_train_all = cell(all_modes, 1);
for m = 1:all_modes
    mat_path = fullfile(te_root, sprintf('M%d', m), sprintf('m%dd00.mat', m));
    var_name = sprintf('m%dd00', m);
    Y_train_all{m} = load_tep_data(mat_path, var_name, long_len_train, mu_all{m}, sigma_all{m});
end

Y_train = [Y_train_all{:}];  % Concatenate all modes
fprintf('  Training set size: %dx%d\n', size(Y_train, 1), size(Y_train, 2));

%% 5. Compute control limits for each variant
fprintf('\n5. Computing control limits for each variant...\n');

R_limits = zeros(n_variants, 1);
R_train_all = cell(n_variants, 1);

for v = 1:n_variants
    D_K = results(v).D_final;

    R_train = zeros(1, size(Y_train, 2));
    for i = 1:size(Y_train, 2)
        y = Y_train(:, i);
        x = omp(D_K, y, sparsity);
        R_train(i) = norm(y - D_K * x, 2)^2;
    end

    % KDE-based control limit
    [f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
    idx_R = find(f_R >= 1 - alpha, 1, 'first');
    R_limits(v) = xi_R(idx_R);
    R_train_all{v} = R_train;

    fprintf('  %s: R_limit = %.6f\n', variants{v}, R_limits(v));
end

%% 6. Monitoring for 21 faults
fprintf('\n6. Monitoring 21 faults for each variant...\n');

% Storage for results
monitoring_results = struct();
for v = 1:n_variants
    monitoring_results(v).name = variants{v};
    monitoring_results(v).R_fault_all = cell(n_faults, 1);
    monitoring_results(v).FDR = zeros(n_faults, all_modes);
    monitoring_results(v).FAR = zeros(n_faults, all_modes);
end

% Load normal data for test sequence
Y_normal_all = cell(all_modes, 1);
for m = 1:all_modes
    mat_path = fullfile(te_root, sprintf('M%d', m), sprintf('m%dd00.mat', m));
    var_name = sprintf('m%dd00', m);
    Y_temp = load_tep_data(mat_path, var_name, long_len_train, mu_all{m}, sigma_all{m});
    Y_normal_all{m} = Y_temp(:, 1:n_normal_per_mode);
end

for f = 1:n_faults
    fprintf('  Processing Fault %02d...\n', f);
    fault_id = sprintf('%02d', f);

    % Load fault data for each mode
    Y_fault_modes = cell(all_modes, 1);
    for m = 1:all_modes
        var_name = sprintf('m%dd%s', m, fault_id);
        mat_path = fullfile(te_root, sprintf('M%d', m), [var_name '.mat']);

        if exist(mat_path, 'file')
            Y_fault_modes{m} = load_tep_data(mat_path, var_name, n_fault_per_mode, mu_all{m}, sigma_all{m});
        else
            % If fault file doesn't exist, use zeros
            Y_fault_modes{m} = zeros(size(Y_normal_all{1}, 1), n_fault_per_mode);
            fprintf('    Warning: %s not found\n', mat_path);
        end
    end

    % Construct test sequence: [200 normal + 1000 fault] per mode, concatenated
    Y_test = [];
    mode_lengths = zeros(all_modes, 1);
    for m = 1:all_modes
        Y_mode = [Y_normal_all{m}, Y_fault_modes{m}];
        mode_lengths(m) = size(Y_mode, 2);
        Y_test = [Y_test, Y_mode];
    end

    % Monitor with each variant
    for v = 1:n_variants
        D_K = results(v).D_final;
        R_limit = R_limits(v);

        R_fault = zeros(1, size(Y_test, 2));
        for i = 1:size(Y_test, 2)
            y = Y_test(:, i);
            x = omp(D_K, y, sparsity);
            R_fault(i) = norm(y - D_K * x, 2)^2;
        end

        monitoring_results(v).R_fault_all{f} = R_fault;

        % Calculate FDR and FAR per mode
        start_idx = 1;
        for m = 1:all_modes
            Lm = mode_lengths(m);
            n_norm = min(n_normal_per_mode, Lm);

            idx_normal = start_idx:(start_idx + n_norm - 1);
            idx_fault = (start_idx + n_norm):(start_idx + Lm - 1);

            Rn = R_fault(idx_normal);
            Rm = R_fault(idx_fault);

            monitoring_results(v).FAR(f, m) = sum(Rn > R_limit) / numel(Rn);
            monitoring_results(v).FDR(f, m) = sum(Rm > R_limit) / numel(Rm);

            start_idx = start_idx + Lm;
        end
    end
end

%% 7. Plot monitoring results for selected faults
fprintf('\n7. Plotting monitoring results...\n');

% Create figures directory
fig_dir = fullfile(results_dir, 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

% Color scheme for variants
colors = {
    '#390099',  % DgCDL - deep purple
    '#FF5733',  % w/o_AAR - orange
    '#28A745',  % w/o_PSP - green
    '#FFC107'   % w/o_Both - yellow
};

% Plot for selected faults (1, 5, 10, 15, 20)
selected_faults = [1, 5, 10, 15, 20];

for fidx = 1:numel(selected_faults)
    f = selected_faults(fidx);
    fault_id = sprintf('%02d', f);

    fig = figure('Name', sprintf('Fault %s Ablation', fault_id), ...
                 'Position', [50 50 1800 900]);

    for v = 1:n_variants
        subplot(2, 2, v);

        R_fault = monitoring_results(v).R_fault_all{f};
        R_limit = R_limits(v);
        xs = 1:numel(R_fault);

        % Plot SPE statistics
        p1 = plot(xs, R_fault, 'LineWidth', 2, 'Color', colors{v});
        hold on;

        % Plot control limit
        p2 = yline(R_limit, '--', 'LineWidth', 2, 'Color', '#FF0054');

        % Add mode boundaries and fault zones
        ylims = ylim;
        cumlen = cumsum([n_normal_per_mode + n_fault_per_mode] * ones(1, all_modes));

        % Fault zone shading
        start_idx = 1;
        for m = 1:all_modes
            fs = start_idx + n_normal_per_mode;
            fe = start_idx + n_normal_per_mode + n_fault_per_mode - 1;
            p3 = patch([fs fe fe fs], [ylims(1) ylims(1) ylims(2) ylims(2)], ...
                [255 84 0] / 255, 'FaceAlpha', 0.15, 'EdgeColor', 'none');
            start_idx = start_idx + n_normal_per_mode + n_fault_per_mode;
        end

        % Mode boundaries
        for m = 1:(all_modes-1)
            p4 = xline(cumlen(m), 'k--', 'LineWidth', 2, 'Color', '#FFBD00');
        end

        % Add FDR/FAR labels
        y_text = ylims(2) - 0.05 * (ylims(2) - ylims(1));
        start_idx = 1;
        for m = 1:all_modes
            seg_end = start_idx + n_normal_per_mode + n_fault_per_mode - 1;
            fdr = monitoring_results(v).FDR(f, m);
            far = monitoring_results(v).FAR(f, m);
            label = sprintf('FDR=%.4f\nFAR=%.4f', fdr, far);
            x_pos = (start_idx + seg_end) / 2;
            text(x_pos, y_text, label, 'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'top', 'FontSize', 12, ...
                'Color', [0.2 0.2 0.2], 'FontWeight', 'bold');
            start_idx = seg_end + 1;
        end

        xlabel('Samples');
        ylabel('SPE');
        title(sprintf('%s', variants{v}), 'Interpreter', 'none');
        grid off;

        % Calculate average FDR and FAR
        avg_fdr = mean(monitoring_results(v).FDR(f, :));
        avg_far = mean(monitoring_results(v).FAR(f, :));
        subtitle(sprintf('Avg FDR=%.4f, Avg FAR=%.4f', avg_fdr, avg_far));

        hold off;
    end

    sgtitle(sprintf('Fault %s - Ablation Comparison (M1-M3)', fault_id), ...
            'FontSize', 20, 'FontWeight', 'bold');

    % Save figure
    saveas(fig, fullfile(fig_dir, sprintf('ablation_fault%s.fig', fault_id)));
    saveas(fig, fullfile(fig_dir, sprintf('ablation_fault%s.png', fault_id)));
    fprintf('  Saved: ablation_fault%s.png\n', fault_id);
end

%% 8. Summary statistics
fprintf('\n========== Summary Statistics ==========\n');

% Calculate average FDR and FAR for each variant
fprintf('\n%-12s | %10s | %10s | %10s | %10s\n', 'Variant', 'Avg FDR', 'Avg FAR', 'Avg NMSE', 'Avg PSD(deg)');
fprintf('%s\n', repmat('-', 1, 60));

summary_table = zeros(n_variants, 4);
for v = 1:n_variants
    avg_fdr = mean(monitoring_results(v).FDR(:));
    avg_far = mean(monitoring_results(v).FAR(:));
    avg_nmse = mean(results(v).NMSE);
    avg_psd = mean(results(v).PSD);

    summary_table(v, :) = [avg_fdr, avg_far, avg_nmse, avg_psd];
    fprintf('%-12s | %10.4f | %10.4f | %10.4f | %10.4f\n', ...
            variants{v}, avg_fdr, avg_far, avg_nmse, avg_psd);
end

%% 9. Plot summary bar chart
fprintf('\n9. Plotting summary bar chart...\n');

fig_summary = figure('Name', 'Ablation Summary', 'Position', [100 100 1400 500]);

% FDR comparison
subplot(1, 3, 1);
bar_data_fdr = summary_table(:, 1);
b1 = bar(bar_data_fdr);
b1.FaceColor = 'flat';
for v = 1:n_variants
    b1.CData(v, :) = sscanf(colors{v}(2:end), '%2x%2x%2x') / 255;
end
set(gca, 'XTickLabel', variants);
ylabel('Average FDR (%)');
title('Fault Detection Rate');
xtickangle(15);
grid on;

% FAR comparison
subplot(1, 3, 2);
bar_data_far = summary_table(:, 2);
b2 = bar(bar_data_far);
b2.FaceColor = 'flat';
for v = 1:n_variants
    b2.CData(v, :) = sscanf(colors{v}(2:end), '%2x%2x%2x') / 255;
end
set(gca, 'XTickLabel', variants);
ylabel('Average FAR (%)');
title('False Alarm Rate');
xtickangle(15);
grid on;

% NMSE and PSD comparison
subplot(1, 3, 3);
bar_data_metrics = summary_table(:, [3, 4]);
b3 = bar(bar_data_metrics);
set(gca, 'XTickLabel', variants);
ylabel('Value');
title('NMSE & PSD');
legend({'NMSE', 'PSD (deg)'}, 'Location', 'northwest');
xtickangle(15);
grid on;

sgtitle('DgCDL Ablation Study Summary', 'FontSize', 20, 'FontWeight', 'bold');

saveas(fig_summary, fullfile(fig_dir, 'ablation_summary.fig'));
saveas(fig_summary, fullfile(fig_dir, 'ablation_summary.png'));
fprintf('  Saved: ablation_summary.png\n');

%% 10. Save monitoring results
fprintf('\n10. Saving monitoring results...\n');

ablation_monitoring = struct();
ablation_monitoring.variants = variants;
ablation_monitoring.monitoring_results = monitoring_results;
ablation_monitoring.R_limits = R_limits;
ablation_monitoring.summary_table = summary_table;
ablation_monitoring.n_faults = n_faults;
ablation_monitoring.all_modes = all_modes;
ablation_monitoring.n_normal_per_mode = n_normal_per_mode;
ablation_monitoring.n_fault_per_mode = n_fault_per_mode;

save(fullfile(results_dir, 'DgCDL_ablation_monitoring.mat'), 'ablation_monitoring');
fprintf('  Monitoring results saved to: ablation_results/DgCDL_ablation_monitoring.mat\n');

% Export FDR/FAR table to CSV
fprintf('\n11. Exporting FDR/FAR table to CSV...\n');

% Create detailed table
rows = n_faults * all_modes;
fault_ids_col = zeros(rows, 1);
mode_labels_col = cell(rows, 1);
FDR_cols = zeros(rows, n_variants);
FAR_cols = zeros(rows, n_variants);

for f = 1:n_faults
    for m = 1:all_modes
        row = (f - 1) * all_modes + m;
        fault_ids_col(row) = f;
        mode_labels_col{row} = sprintf('M%d', m);
        for v = 1:n_variants
            FDR_cols(row, v) = round(monitoring_results(v).FDR(f, m), 4);
            FAR_cols(row, v) = round(monitoring_results(v).FAR(f, m), 4);
        end
    end
end

% Build table
T = table(fault_ids_col, mode_labels_col, ...
          FDR_cols(:, 1), FAR_cols(:, 1), ...
          FDR_cols(:, 2), FAR_cols(:, 2), ...
          FDR_cols(:, 3), FAR_cols(:, 3), ...
          FDR_cols(:, 4), FAR_cols(:, 4), ...
          'VariableNames', {'Fault', 'Mode', ...
                           'FDR_DgCDL', 'FAR_DgCDL', ...
                           'FDR_woAAR', 'FAR_woAAR', ...
                           'FDR_woPSP', 'FAR_woPSP', ...
                           'FDR_woBoth', 'FAR_woBoth'});

csv_file = fullfile(results_dir, 'ablation_FDR_FAR_table.csv');
writetable(T, csv_file);
fprintf('  FDR/FAR table saved to: %s\n', csv_file);

fprintf('\n========== DgCDL Ablation Monitoring Finished ==========\n');

%% ==================== Helper Functions ====================

function [Y, mu_out, sigma_out] = load_tep_data(mat_path, var_name, long_len, mu_in, sigma_in)
    S = load(mat_path, var_name);
    X = S.(var_name);

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    X = X(1:long_len, :);

    if nargin < 4 || isempty(mu_in) || nargin < 5 || isempty(sigma_in)
        mu_out = mean(X, 1);
        sigma_out = std(X, 0, 1);
    else
        mu_out = mu_in;
        sigma_out = sigma_in;
    end

    sigma_out(sigma_out < 1e-8) = 1e-8;
    X = (X - mu_out) ./ sigma_out;
    Y = X.';
end

function x = omp(D, y, sparsity)
    K = size(D, 2);
    x = zeros(K, 1);
    r = y;
    idx_set = [];

    for s = 1:sparsity
        proj = D' * r;
        [~, idx] = max(abs(proj));
        if ismember(idx, idx_set)
            break;
        end
        idx_set = [idx_set, idx];
        Ds = D(:, idx_set);
        xs = Ds \ y;
        r = y - Ds * xs;
    end

    if ~isempty(idx_set)
        x(idx_set) = xs;
    end
end
