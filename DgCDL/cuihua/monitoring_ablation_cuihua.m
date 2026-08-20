% DgCDL Ablation Monitoring on Cuihua Dataset
% Monitors all 4 ablation variants on Cuihua test data (M1-M3)
%
% Variants:
%   1. DgCDL      - Full method (AAR + PSP)
%   2. w/o_AAR   - Without Adaptive Atom Replacement
%   3. w/o_PSP   - Without Principal Subspace Preservation
%   4. w/o_Both  - Without both mechanisms
%
% Fault Ranges (relative to each mode):
%   M1: 790-919
%   M2: 925-941
%   M3: 713-766

clear; clc; close all;
rng(42);

% Global font settings
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 14);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontWeight', 'bold');
set(0, 'DefaultTextFontSize', 14);

fprintf('========== DgCDL Ablation Monitoring on Cuihua Dataset ==========\n');

%% 1. Load ablation results
this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir)
    this_dir = pwd;
end

results_dir = fullfile(this_dir, 'ablation_results');
ablation_file = fullfile(results_dir, 'DgCDL_ablation_cuihua_results.mat');

if ~exist(ablation_file, 'file')
    fprintf('Ablation results not found. Running DgCDL_ablation_cuihua.m...\n');
    run(fullfile(this_dir, 'DgCDL_ablation_cuihua.m'));
end

load(ablation_file, 'ablation_results');
fprintf('Loaded ablation results from: %s\n', ablation_file);

variants = ablation_results.variants;
results = ablation_results.results;
params = ablation_results.params;

n_variants = numel(variants);
sparsity = params.sparsity;
all_modes = 3;

%% 2. Define fault ranges
fault_ranges = [790 919; 925 941; 713 766];
fprintf('\nFault ranges:\n');
for m = 1:all_modes
    fprintf('  Mode %d: %d - %d\n', m, fault_ranges(m, 1), fault_ranges(m, 2));
end

%% 3. Load test data
fprintf('\n3. Loading test data...\n');

Y_test_all = cell(all_modes, 1);
seg_len = zeros(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(this_dir, sprintf('test_data_F%d.mat', m));
    S = load(mat_path, 'test_data');
    data = S.test_data;

    if iscell(data)
        data = cell2mat(data);
    end

    if size(data, 1) > size(data, 2)
        data = data';
    end

    Y_test_all{m} = data;
    seg_len(m) = size(data, 2);
    fprintf('  Mode %d: %dx%d (features x samples)\n', m, size(data, 1), size(data, 2));
end

% Concatenate all test data
Y_test = [Y_test_all{:}];
offsets = cumsum(seg_len);
n_total = size(Y_test, 2);

fprintf('  Total test samples: %d\n', n_total);

%% 4. Load training data for control limit estimation
fprintf('\n4. Loading training data for control limit...\n');

Y_train = [];
for m = 1:all_modes
    mat_path = fullfile(this_dir, sprintf('data_selected_F%d.mat', m));
    S = load(mat_path, 'data_selected');
    data = S.data_selected;

    if iscell(data)
        data = cell2mat(data);
    end

    if size(data, 1) > size(data, 2)
        data = data';
    end

    Y_train = [Y_train, data];
end
fprintf('  Training set size: %dx%d\n', size(Y_train, 1), size(Y_train, 2));

%% 5. Compute control limits and R statistics for each variant
fprintf('\n5. Computing control limits and monitoring...\n');

alpha = 0.01;  % 99% confidence

monitoring_results = struct();
for v = 1:n_variants
    monitoring_results(v).name = variants{v};
    monitoring_results(v).R_test = [];
    monitoring_results(v).R_limit = 0;
    monitoring_results(v).FAR_stat = zeros(1, all_modes);
    monitoring_results(v).FDR_stat = zeros(1, all_modes);
end

for v = 1:n_variants
    D_K = results(v).D_final;
    fprintf('\n  Processing variant: %s\n', variants{v});

    % Compute R statistics on training data
    R_train = zeros(1, size(Y_train, 2));
    for i = 1:size(Y_train, 2)
        y = Y_train(:, i);
        x = omp(D_K, y, sparsity);
        R_train(i) = norm(y - D_K * x, 2)^2;
    end

    % KDE-based control limit
    [f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
    idx_R = find(f_R >= 1 - alpha, 1, 'first');
    R_limit = xi_R(idx_R);
    monitoring_results(v).R_limit = R_limit;
    fprintf('    R_limit = %.6f\n', R_limit);

    % Compute R statistics on test data
    R_test = zeros(1, n_total);
    for i = 1:n_total
        y = Y_test(:, i);
        x = omp(D_K, y, sparsity);
        R_test(i) = norm(y - D_K * x, 2)^2;
    end
    monitoring_results(v).R_test = R_test;

    % Calculate FAR and FDR for each mode
    for m = 1:all_modes
        seg_start = 1;
        if m > 1
            seg_start = offsets(m-1) + 1;
        end
        seg_end = offsets(m);

        fs = fault_ranges(m, 1);
        fe = fault_ranges(m, 2);

        R_seg = R_test(seg_start:seg_end);

        normal_idx = setdiff(1:numel(R_seg), fs:fe);
        fault_idx = fs:min(fe, numel(R_seg));

        R_seg_normal = R_seg(normal_idx);
        R_seg_fault = R_seg(fault_idx);

        if ~isempty(R_seg_normal)
            monitoring_results(v).FAR_stat(m) = sum(R_seg_normal > R_limit) / numel(R_seg_normal);
        end
        if ~isempty(R_seg_fault)
            monitoring_results(v).FDR_stat(m) = sum(R_seg_fault > R_limit) / numel(R_seg_fault);
        end
    end

    fprintf('    FAR per mode: %.4f, %.4f, %.4f\n', monitoring_results(v).FAR_stat);
    fprintf('    FDR per mode: %.4f, %.4f, %.4f\n', monitoring_results(v).FDR_stat);
end

%% 6. Create figures directory
fig_dir = fullfile(this_dir, 'figs');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 7. Plot monitoring results for each variant
fprintf('\n7. Plotting monitoring results...\n');

% Color scheme
colors = {
    '#390099',  % DgCDL - deep purple
    '#FF5733',  % w/o_AAR - orange
    '#28A745',  % w/o_PSP - green
    '#9D4EDD'   % w/o_Both - violet
};

for v = 1:n_variants
    R_test = monitoring_results(v).R_test;
    R_limit = monitoring_results(v).R_limit;
    FAR_stat = monitoring_results(v).FAR_stat;
    FDR_stat = monitoring_results(v).FDR_stat;

    % Calculate average FDR and FAR
    avg_FDR = mean(FDR_stat);
    avg_FAR = mean(FAR_stat);

    % Create figure
    fig = figure('Name', sprintf('DgCDL Ablation - %s', variants{v}), ...
                 'Position', [0 100 1800 700]);
    ax = axes(fig);

    % Plot statistics
    xs = 1:numel(R_test);
    p1 = plot(xs, R_test, 'LineWidth', 3, 'DisplayName', 'Statistics', 'Color', colors{v});
    hold on;
    set(gca, 'YScale', 'log');

    % Plot control limit
    p2 = yline(R_limit, '--', 'LineWidth', 3, 'DisplayName', 'Control Limit', 'Color', '#FF0054');

    % Get y limits for patches
    ylims = ylim;

    % Plot fault zones
    p3 = [];
    for m = 1:all_modes
        offset = 0;
        if m > 1
            offset = offsets(m - 1);
        end
        fs = fault_ranges(m, 1);
        fe = fault_ranges(m, 2);
        if isfinite(fs) && isfinite(fe) && fs > 0 && fe >= fs
            fs_adj = max(1, min(fs, seg_len(m)));
            fe_adj = max(fs_adj, min(fe, seg_len(m)));
            p3 = patch([offset + fs_adj, offset + fe_adj, offset + fe_adj, offset + fs_adj], ...
                       [ylims(1), ylims(1), ylims(2), ylims(2)], ...
                       [255 84 0] / 255, 'FaceAlpha', 0.2, 'EdgeColor', 'none', ...
                       'DisplayName', 'Fault Zone');
            if exist('uistack', 'file') == 2
                uistack(p3, 'bottom');
            end
        end
    end

    % Plot mode boundaries
    p4 = [];
    for m = 1:(all_modes - 1)
        p4 = xline(offsets(m), 'k--', 'LineWidth', 5, 'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
    end

    % Set axis properties
    xlabel('Samples');
    ylabel('R');
    xlim([1 numel(R_test)]);
    grid off;
    set(gca, 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

    % Create legend
    handles = p1;
    if ~isempty(p2), handles(end+1) = p2; end
    if ~isempty(p3), handles(end+1) = p3; end
    if ~isempty(p4), handles(end+1) = p4; end
    legend(handles, 'Location', 'best');

    % Add FDR/FAR labels for each mode
    ylims = ylim;
    y_text = ylims(2) - 0.02 * (ylims(2) - ylims(1));
    for m = 1:all_modes
        seg_start = 1;
        if m > 1
            seg_start = offsets(m - 1) + 1;
        end
        seg_end = offsets(m);

        label = sprintf('FDR=%.2f%% , FAR=%.2f%%', FDR_stat(m) * 100, FAR_stat(m) * 100);
        x_pos = (seg_start + seg_end) / 2;
        text(x_pos, y_text, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
             'FontSize', 16, 'Color', [0.2 0.2 0.2], 'Interpreter', 'none', 'FontWeight', 'bold');
    end

    % Set title with average FDR and FAR
    title(sprintf('%s - Avg FDR=%.2f%% , Avg FAR=%.2f%%', variants{v}, avg_FDR * 100, avg_FAR * 100), ...
          'FontSize', 18, 'Interpreter', 'none');

    hold off;

    % Save figure
    variant_safe = strrep(variants{v}, '/', '_');
    saveas(fig, fullfile(fig_dir, sprintf('ablation_%s.fig', variant_safe)));
    saveas(fig, fullfile(fig_dir, sprintf('ablation_%s.png', variant_safe)));
    fprintf('  Saved: ablation_%s.png\n', variant_safe);
end

%% 8. Create combined comparison figure
fprintf('\n8. Creating combined comparison figure...\n');

fig_combined = figure('Name', 'DgCDL Ablation Comparison', 'Position', [50 50 1800 900]);

for v = 1:n_variants
    subplot(2, 2, v);

    R_test = monitoring_results(v).R_test;
    R_limit = monitoring_results(v).R_limit;
    FAR_stat = monitoring_results(v).FAR_stat;
    FDR_stat = monitoring_results(v).FDR_stat;

    avg_FDR = mean(FDR_stat);
    avg_FAR = mean(FAR_stat);

    xs = 1:numel(R_test);
    p1 = plot(xs, R_test, 'LineWidth', 2, 'Color', colors{v});
    hold on;
    set(gca, 'YScale', 'log');

    p2 = yline(R_limit, '--', 'LineWidth', 2, 'Color', '#FF0054');

    ylims = ylim;

    % Fault zones
    for m = 1:all_modes
        offset = 0;
        if m > 1
            offset = offsets(m - 1);
        end
        fs = fault_ranges(m, 1);
        fe = fault_ranges(m, 2);
        if isfinite(fs) && isfinite(fe) && fs > 0 && fe >= fs
            fs_adj = max(1, min(fs, seg_len(m)));
            fe_adj = max(fs_adj, min(fe, seg_len(m)));
            patch([offset + fs_adj, offset + fe_adj, offset + fe_adj, offset + fs_adj], ...
                  [ylims(1), ylims(1), ylims(2), ylims(2)], ...
                  [255 84 0] / 255, 'FaceAlpha', 0.15, 'EdgeColor', 'none');
        end
    end

    % Mode boundaries
    for m = 1:(all_modes - 1)
        xline(offsets(m), 'k--', 'LineWidth', 3, 'Color', '#FFBD00');
    end

    % FDR/FAR labels
    ylims = ylim;
    y_text = ylims(2) - 0.02 * (ylims(2) - ylims(1));
    for m = 1:all_modes
        seg_start = 1;
        if m > 1
            seg_start = offsets(m - 1) + 1;
        end
        seg_end = offsets(m);

        label = sprintf('FDR=%.1f%%\nFAR=%.1f%%', FDR_stat(m) * 100, FAR_stat(m) * 100);
        x_pos = (seg_start + seg_end) / 2;
        text(x_pos, y_text, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
             'FontSize', 11, 'Color', [0.2 0.2 0.2], 'FontWeight', 'bold');
    end

    xlabel('Samples');
    ylabel('R');
    xlim([1 numel(R_test)]);
    grid off;

    title(sprintf('%s\nAvg FDR=%.2f%% , Avg FAR=%.2f%%', variants{v}, avg_FDR * 100, avg_FAR * 100), ...
          'FontSize', 14, 'Interpreter', 'none');

    hold off;
end

sgtitle('DgCDL Ablation Study on Cuihua Dataset (M1-M3)', 'FontSize', 18, 'FontWeight', 'bold');

saveas(fig_combined, fullfile(fig_dir, 'ablation_comparison.fig'));
saveas(fig_combined, fullfile(fig_dir, 'ablation_comparison.png'));
fprintf('  Saved: ablation_comparison.png\n');

%% 9. Print summary table
fprintf('\n========== Summary Table ==========\n');
fprintf('%-12s | %10s | %10s | %10s | %10s\n', 'Variant', 'Avg FDR', 'Avg FAR', 'Avg NMSE', 'Avg PSD(deg)');
fprintf('%s\n', repmat('-', 1, 60));

for v = 1:n_variants
    avg_fdr = mean(monitoring_results(v).FDR_stat);
    avg_far = mean(monitoring_results(v).FAR_stat);
    avg_nmse = mean(results(v).NMSE);
    avg_psd = mean(results(v).PSD);

    fprintf('%-12s | %9.2f%% | %9.2f%% | %10.4f | %10.4f\n', ...
            variants{v}, avg_fdr * 100, avg_far * 100, avg_nmse, avg_psd);
end

%% 10. Save monitoring results
fprintf('\n10. Saving monitoring results...\n');

ablation_monitoring = struct();
ablation_monitoring.variants = variants;
ablation_monitoring.monitoring_results = monitoring_results;
ablation_monitoring.fault_ranges = fault_ranges;
ablation_monitoring.seg_len = seg_len;
ablation_monitoring.offsets = offsets;
ablation_monitoring.params = params;

save(fullfile(results_dir, 'DgCDL_ablation_cuihua_monitoring.mat'), 'ablation_monitoring');
fprintf('  Saved to: ablation_results/DgCDL_ablation_cuihua_monitoring.mat\n');

fprintf('\n========== DgCDL Ablation Monitoring on Cuihua Finished ==========\n');

%% ==================== Helper Functions ====================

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
