% GILDL Monitoring on Cuihua dataset (M1-M3)
% Monitors GILDL dictionary on cuihua test data
%
% Test data: test_data_F1.mat, test_data_F2.mat, test_data_F3.mat
% Fault ranges: M1: 790-919, M2: 925-941, M3: 713-766

clear; clc; close all;
rng(42);

% Global font settings
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 14);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontWeight', 'bold');
set(0, 'DefaultTextFontSize', 14);

fprintf('========== GILDL Monitoring on Cuihua Dataset ==========\n');

%% 1. Load GILDL results
this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir)
    this_dir = pwd;
end

results_file = fullfile(this_dir, 'gildl_cuihua_results.mat');
if ~exist(results_file, 'file')
    fprintf('GILDL results not found. Running GILDL_learn_D_cuihua.m...\n');
    run(fullfile(this_dir, 'GILDL_learn_D_cuihua.m'));
end

load(results_file, 'gildl_cuihua_results');
fprintf('Loaded GILDL results from: %s\n', results_file);

D_K = gildl_cuihua_results.D_final;
sparsity = gildl_cuihua_results.parameters.sparsity;
all_modes = 3;

fprintf('  Dictionary size: %dx%d\n', size(D_K, 1), size(D_K, 2));
fprintf('  Sparsity: %d\n', sparsity);

%% 2. Define fault ranges
fault_ranges = [790 919; 925 941; 713 766];
fprintf('\nFault ranges:\n');
for m = 1:all_modes
    fprintf('  Mode %d: %d - %d\n', m, fault_ranges(m, 1), fault_ranges(m, 2));
end

%% 3. Locate cuihua data directory
data_dir = fullfile(fileparts(this_dir), 'DgCDL', 'cuihua');
if ~exist(data_dir, 'dir')
    data_dir = fullfile(fileparts(fileparts(this_dir)), 'DgCDL', 'cuihua');
end
if ~exist(data_dir, 'dir')
    error('Cannot find cuihua data directory.');
end
fprintf('Data directory: %s\n', data_dir);

%% 4. Load training data for control limit
fprintf('\n4. Loading training data for control limit...\n');

Y_train = [];
for m = 1:all_modes
    mat_path = fullfile(data_dir, sprintf('data_selected_F%d.mat', m));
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

%% 5. Load test data
fprintf('\n5. Loading test data...\n');

Y_test_all = cell(all_modes, 1);
seg_len = zeros(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(data_dir, sprintf('test_data_F%d.mat', m));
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

%% 6. Compute R statistics on training data and control limit
fprintf('\n6. Computing control limit...\n');

alpha = 0.01;  % 99% confidence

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
fprintf('  R_limit = %.6f\n', R_limit);

%% 7. Compute R statistics on test data
fprintf('\n7. Computing test statistics...\n');

R_test = zeros(1, n_total);
for i = 1:n_total
    y = Y_test(:, i);
    x = omp(D_K, y, sparsity);
    R_test(i) = norm(y - D_K * x, 2)^2;
end

%% 8. Calculate FAR and FDR for each mode
fprintf('\n8. Calculating FAR and FDR...\n');

FAR_stat = zeros(1, all_modes);
FDR_stat = zeros(1, all_modes);

for m = 1:all_modes
    seg_start = 1;
    if m > 1
        seg_start = offsets(m-1) + 1;
    end
    seg_end = offsets(m);

    fs = fault_ranges(m, 1);
    fe = fault_ranges(m, 2);

    R_seg = R_test(seg_start:seg_end);

    % Normal samples (not in fault range)
    normal_idx = setdiff(1:numel(R_seg), fs:fe);
    % Fault samples
    fault_idx = fs:min(fe, numel(R_seg));

    R_seg_normal = R_seg(normal_idx);
    R_seg_fault = R_seg(fault_idx);

    if ~isempty(R_seg_normal)
        FAR_stat(m) = sum(R_seg_normal > R_limit) / numel(R_seg_normal);
    end
    if ~isempty(R_seg_fault)
        FDR_stat(m) = sum(R_seg_fault > R_limit) / numel(R_seg_fault);
    end

    fprintf('  Mode %d: FAR=%.4f, FDR=%.4f\n', m, FAR_stat(m), FDR_stat(m));
end

avg_FAR = mean(FAR_stat);
avg_FDR = mean(FDR_stat);
fprintf('\n  Average FAR: %.4f\n', avg_FAR);
fprintf('  Average FDR: %.4f\n', avg_FDR);

%% 9. Create figures directory
fig_dir = fullfile(this_dir, 'figs');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 10. Plot monitoring results
fprintf('\n10. Plotting monitoring results...\n');

fig_monitor = figure('Name', 'GILDL Cuihua Monitoring', 'Position', [0 100 1800 700]);
ax = axes(fig_monitor);

% Plot statistics
xs = 1:numel(R_test);
p1 = plot(xs, R_test, 'LineWidth', 3, 'DisplayName', 'Statistics', 'Color', '#390099');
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
title(sprintf('GILDL - Avg FDR=%.2f%% , Avg FAR=%.2f%%', avg_FDR * 100, avg_FAR * 100), ...
      'FontSize', 18);

hold off;

% Save figure
saveas(fig_monitor, fullfile(fig_dir, 'GILDL_cuihua_monitoring.fig'));
saveas(fig_monitor, fullfile(fig_dir, 'GILDL_cuihua_monitoring.png'));
fprintf('  Saved: GILDL_cuihua_monitoring.png\n');

%% 11. Save monitoring results
fprintf('\n11. Saving monitoring results...\n');

gildl_cuihua_monitoring = struct();
gildl_cuihua_monitoring.method = 'GILDL_Cuihua';
gildl_cuihua_monitoring.dictionary_size = size(D_K);
gildl_cuihua_monitoring.sparsity = sparsity;
gildl_cuihua_monitoring.R_limit = R_limit;
gildl_cuihua_monitoring.R_train = R_train;
gildl_cuihua_monitoring.R_test = R_test;
gildl_cuihua_monitoring.FAR_stat = FAR_stat;
gildl_cuihua_monitoring.FDR_stat = FDR_stat;
gildl_cuihua_monitoring.avg_FAR = avg_FAR;
gildl_cuihua_monitoring.avg_FDR = avg_FDR;
gildl_cuihua_monitoring.fault_ranges = fault_ranges;
gildl_cuihua_monitoring.seg_len = seg_len;
gildl_cuihua_monitoring.offsets = offsets;

save('gildl_cuihua_monitoring_results.mat', 'gildl_cuihua_monitoring');
fprintf('  Saved to: gildl_cuihua_monitoring_results.mat\n');

%% 12. Print summary
fprintf('\n========== Summary ==========\n');
fprintf('Method: GILDL\n');
fprintf('Dictionary: %dx%d\n', size(D_K, 1), size(D_K, 2));
fprintf('Control Limit (99%%): %.6f\n', R_limit);
fprintf('\nPer-mode results:\n');
fprintf('  Mode 1: FAR=%.2f%%, FDR=%.2f%%\n', FAR_stat(1)*100, FDR_stat(1)*100);
fprintf('  Mode 2: FAR=%.2f%%, FDR=%.2f%%\n', FAR_stat(2)*100, FDR_stat(2)*100);
fprintf('  Mode 3: FAR=%.2f%%, FDR=%.2f%%\n', FAR_stat(3)*100, FDR_stat(3)*100);
fprintf('\nOverall:\n');
fprintf('  Average FAR: %.2f%%\n', avg_FAR*100);
fprintf('  Average FDR: %.2f%%\n', avg_FDR*100);

fprintf('\n========== GILDL Monitoring on Cuihua Finished ==========\n');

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
