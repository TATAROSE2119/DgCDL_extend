%% EaLDL on catalytic dataset (F1–F3) with monitoring
% - Training data: SVD_DL/cuihua/data_selected_F1/F2/F3.mat (no preprocessing)
% - Test data   : SVD_DL/cuihua/test_data_F1/F2/F3.mat (no preprocessing)
% - Algorithm   : identical steps to EaLDL_TE/EaLDL_learn_D_TE.m
% - Output      : concatenated monitoring curve (F1->F2->F3) and per-mode FAR/FDR

clear; clc; close all;
rng(42);

this_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(this_dir, '..', 'EaLDL_TE'));  % reuse EaLDL core functions

fprintf('========== EaLDL · Catalytic dataset (F1–F3) ==========\n');

%% Hyper-parameters (same as EaLDL_TE)
params.K       = 80;
params.T       = 4;
params.xi      = 0.01;
params.lambda2 = 1;
params.iter    = 50;
params.lambda1 = 0.1;

fprintf('Parameters:\n');
fprintf('  K       = %d\n', params.K);
fprintf('  T       = %d\n', params.T);
fprintf('  xi      = %.3g\n', params.xi);
fprintf('  lambda2 = %.3g\n', params.lambda2);
fprintf('  iter    = %d\n', params.iter);

%% Locate SVD_DL/cuihua directory
cwd = this_dir;
cuihua_root = '';
for up = 0:4
    base = cwd;
    for k = 1:up
        base = fileparts(base);
    end
    candidate = fullfile(base, 'SVD_DL', 'cuihua');
    if exist(candidate, 'dir')
        cuihua_root = candidate;
        break;
    end
end
if isempty(cuihua_root)
    error('EaLDL_cuihua_monitoring:DataNotFound', ...
          'Cannot find SVD_DL/cuihua directory (searched up to 4 levels).');
end
fprintf('Data root: %s\n', cuihua_root);

%% Load training data (F1, F2, F3) without preprocessing
fprintf('\nLoading training data (F1–F3)...\n');

train_files = { ...
    fullfile(cuihua_root, 'data_selected_F1.mat'), ...
    fullfile(cuihua_root, 'data_selected_F2.mat'), ...
    fullfile(cuihua_root, 'data_selected_F3.mat')};
train_vars  = {'data_selected', 'data_selected', 'data_selected'};

Y_train_modes = cell(3, 1);
for i = 1:3
    Y_train_modes{i} = load_cuihua_data(train_files{i}, train_vars{i});  % [features x samples]
    fprintf('  F%d size: %dx%d (features x samples)\n', ...
            i, size(Y_train_modes{i}, 1), size(Y_train_modes{i}, 2));
end

Y1 = Y_train_modes{1};
Y2 = Y_train_modes{2};
Y3 = Y_train_modes{3};

%% Training: EaLDL Algorithm 1 + Algorithm 2 (strictly following EaLDL_TE)
fprintf('\n=== Mode 1: initial learning on F1 ===\n');
[D1, Omega1, D_traj1] = train_initial_mode(Y1, params);

Dictionary_history = cell(3, 1);
Omega_history      = cell(3, 1);
Trajectory_history = cell(3, 1);

Dictionary_history{1} = D1;
Omega_history{1}      = Omega1;
Trajectory_history{1} = D_traj1;

D_prev       = D1;
Omega_global = Omega1;  % Omega^{1,*}

fprintf('=== Mode 2: lifelong update on F2 ===\n');
[D2, Omega2, D_traj2] = train_continuous_update(Y2, D_prev, Omega_global, params);
Dictionary_history{2} = D2;
Omega_history{2}      = Omega2;
Trajectory_history{2} = D_traj2;

Omega_global = update_global_importance(Omega_global, Omega2, D_traj1, D_traj2, params);  % Omega^{2,*}
D_prev = D2;

fprintf('=== Mode 3: lifelong update on F3 ===\n');
[D3, Omega3, D_traj3] = train_continuous_update(Y3, D_prev, Omega_global, params);
Dictionary_history{3} = D3;
Omega_history{3}      = Omega3;
Trajectory_history{3} = D_traj3;

fprintf('Training finished. Final dictionary size: %dx%d\n', size(D3, 1), size(D3, 2));

%% Save training results
D_final_cuihua_ealdl = D3;
save(fullfile(this_dir, 'D_final_cuihua_ealdl.mat'), 'D_final_cuihua_ealdl');

ealdl_cuihua_results = struct();
ealdl_cuihua_results.method             = 'EaLDL_Cuihua';
ealdl_cuihua_results.Dictionary_history = Dictionary_history;
ealdl_cuihua_results.Omega_history      = Omega_history;
ealdl_cuihua_results.Omega_global       = Omega_global;
ealdl_cuihua_results.Trajectory_history = Trajectory_history;
ealdl_cuihua_results.parameters = params;
save(fullfile(this_dir, 'ealdl_cuihua_results.mat'), 'ealdl_cuihua_results');

%% Build training set for SPE limit (concatenate F1–F3 training)
Y_train_all = [Y1, Y2, Y3];
fprintf('\nComputing SPE on training data (for KDE control limit)...\n');

R_train = zeros(1, size(Y_train_all, 2));
for i = 1:size(Y_train_all, 2)
    y = Y_train_all(:, i);
    x = omp_safe(D_final_cuihua_ealdl, y, params.T);
    R_train(i) = norm(y - D_final_cuihua_ealdl * x, 2)^2;
end

alpha = 0.01;  % 99% control limit
[f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
idx_R = find(f_R >= 1 - alpha, 1, 'first');
R_limit = xi_R(idx_R);

fprintf('  #train samples: %d\n', numel(R_train));
fprintf('  R_train range: [%.6f, %.6f]\n', min(R_train), max(R_train));
fprintf('  SPE control limit (99%%): %.6f\n', R_limit);

%% Load test data (F1–F3) without preprocessing
fprintf('\nLoading test data (F1–F3)...\n');

test_files = { ...
    fullfile(cuihua_root, 'test_data_F1.mat'), ...
    fullfile(cuihua_root, 'test_data_F2.mat'), ...
    fullfile(cuihua_root, 'test_data_F3.mat')};
test_vars = {'test_data', 'test_data', 'test_data'};

Y_test_modes = cell(3, 1);
mode_lengths = zeros(3, 1);
for i = 1:3
    Y_test_modes{i} = load_cuihua_data(test_files{i}, test_vars{i});  % [features x samples]
    mode_lengths(i) = size(Y_test_modes{i}, 2);
    fprintf('  Test F%d size: %dx%d (features x samples)\n', ...
            i, size(Y_test_modes{i}, 1), size(Y_test_modes{i}, 2));
end

Y_test_all = [Y_test_modes{1}, Y_test_modes{2}, Y_test_modes{3}];

%% Monitoring on concatenated test sequence (F1->F2->F3)
fprintf('\nRunning monitoring on concatenated test sequence...\n');

R_test = zeros(1, size(Y_test_all, 2));
for i = 1:size(Y_test_all, 2)
    y = Y_test_all(:, i);
    x = omp_safe(D_final_cuihua_ealdl, y, params.T);
    R_test(i) = norm(y - D_final_cuihua_ealdl * x, 2)^2;
end

% Per-mode FAR/FDR using provided fault ranges (inclusive, 1-based)
% Fault ranges dictionary (mode -> [start_idx, end_idx], inclusive)
fault_ranges = struct();
fault_ranges.F1 = [790, 919];  % 129 fault samples
fault_ranges.F2 = [925, 941];  % 16 fault samples
fault_ranges.F3 = [713, 766];  % 53 fault samples

FAR_modes = zeros(3, 1);
FDR_modes = zeros(3, 1);
mode_labels = {'F1'; 'F2'; 'F3'};
fault_markers = zeros(3, 2);   % global start/end indices for plotting

start_idx = 1;
for m = 1:3
    Lm = mode_lengths(m);
    label = mode_labels{m};
    fr_local = fault_ranges.(label);
    % clip to valid range within the mode
    fault_start_local = max(1, min(fr_local(1), Lm));
    fault_end_local   = max(fault_start_local, min(fr_local(2), Lm));

    idx_fault_global = start_idx + (fault_start_local:fault_end_local) - 1;
    idx_mode_global  = start_idx : (start_idx + Lm - 1);
    idx_norm_global  = setdiff(idx_mode_global, idx_fault_global);

    FAR_modes(m) = sum(R_test(idx_norm_global)  > R_limit) / max(numel(idx_norm_global), 1);
    FDR_modes(m) = sum(R_test(idx_fault_global) > R_limit) / max(numel(idx_fault_global), 1);

    fault_markers(m, :) = [idx_fault_global(1), idx_fault_global(end)];

    fprintf('  %s: normal=%d, fault=%d -> FAR=%.4f, FDR=%.4f (fault range [%d, %d])\n', ...
            label, numel(idx_norm_global), numel(idx_fault_global), ...
            FAR_modes(m), FDR_modes(m), fault_start_local, fault_end_local);

    start_idx = start_idx + Lm;
end

FAR_overall = mean(FAR_modes);
FDR_overall = mean(FDR_modes);

%% Plot monitoring curve with mode boundaries (styled)
fprintf('\nSaving monitoring figure...\n');

R_plot       = max(R_test, 1e-12);   % avoid zeros on log axis
R_limit_plot = max(R_limit, 1e-12);

set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontSize', 18);

offsets = cumsum(mode_lengths);
fig_monitor = figure('Name', 'EaLDL Cuihua Monitoring', 'Position', [0 100 1800 700]);
xs = 1:numel(R_plot);
p1 = plot(xs, R_plot, 'LineWidth', 3, 'DisplayName', 'Statistics', 'Color', '#390099');
hold on;
set(gca, 'YScale', 'log');
p2 = yline(R_limit_plot, '--', 'LineWidth', 3, 'DisplayName', 'Control Limit', 'Color', '#FF0054');

% Shade fault ranges
ylims = ylim;
p3 = [];
for m = 1:3
    fs = fault_markers(m, 1);
    fe = fault_markers(m, 2);
    if isfinite(fs) && isfinite(fe) && fs > 0 && fe >= fs
        p3 = patch([fs, fe, fe, fs], ...
                   [ylims(1), ylims(1), ylims(2), ylims(2)], ...
                   [255 84 0] / 255, 'FaceAlpha', 0.2, 'EdgeColor', 'none', ...
                   'DisplayName', 'Fault Zone');
        if exist('uistack', 'file') == 2
            uistack(p3, 'bottom');
        end
    end
end

% Mode boundaries
p4 = [];
for i = 1:numel(offsets) - 1
    p4 = xline(offsets(i), 'k--', 'LineWidth', 5, 'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
end

xlabel('Samples');
ylabel('SPE');
xlim([1 numel(R_plot)]);
grid off;

ylims = ylim;
y_text = ylims(2) - 0.02 * (ylims(2) - ylims(1));
for k = 1:numel(offsets)
    seg_start = 1;
    if k > 1
        seg_start = offsets(k - 1) + 1;
    end
    seg_end = offsets(k);
    if numel(FDR_modes) >= k && numel(FAR_modes) >= k && isfinite(FDR_modes(k)) && isfinite(FAR_modes(k))
        label = sprintf('FDR=%.2f%% , FAR=%.2f%%', FDR_modes(k) * 100, FAR_modes(k) * 100);
        x_pos = (seg_start + seg_end) / 2;
        text(x_pos, y_text, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
            'FontSize', 16, 'Color', [0.2 0.2 0.2], 'Interpreter', 'none', 'FontWeight', 'bold');
    end
end

handles = p1;
if ~isempty(p2), handles(end+1) = p2; end
if exist('p3', 'var') && ~isempty(p3), handles(end+1) = p3; end
if ~isempty(p4), handles(end+1) = p4; end
legend(handles, 'Location', 'west');

fig_path = fullfile(this_dir, 'ealdl_cuihua_monitoring.fig');
savefig(fig_path);
fprintf('  Figure saved: %s\n', fig_path);

%% Build table and save results
FDR_FAR_table = table(mode_labels, round(FAR_modes, 4), round(FDR_modes, 4), ...
                      'VariableNames', {'mode', 'FAR', 'FDR'});

csv_path = fullfile(this_dir, 'FDR_FAR_table_cuihua_ealdl.csv');
writetable(FDR_FAR_table, csv_path);
fprintf('  FAR/FDR table saved: %s\n', csv_path);

monitoring_results = struct();
monitoring_results.method            = 'EaLDL_Cuihua';
monitoring_results.dictionary_size   = size(D_final_cuihua_ealdl);
monitoring_results.sparsity          = params.T;
monitoring_results.R_limit           = R_limit;
monitoring_results.R_train           = R_train;
monitoring_results.R_test            = R_test;
monitoring_results.mode_lengths      = mode_lengths;
monitoring_results.FAR_modes         = FAR_modes;
monitoring_results.FDR_modes         = FDR_modes;
monitoring_results.FAR_overall       = FAR_overall;
monitoring_results.FDR_overall       = FDR_overall;
monitoring_results.alpha             = alpha;
monitoring_results.FDR_FAR_table     = FDR_FAR_table;
monitoring_results.fault_ranges      = fault_ranges;

save(fullfile(this_dir, 'ealdl_cuihua_monitoring_results.mat'), ...
     'monitoring_results');
fprintf('  Monitoring results saved: %s\n', ...
        fullfile(this_dir, 'ealdl_cuihua_monitoring_results.mat'));

fprintf('\n========== EaLDL · Catalytic monitoring finished ==========\n');

%% Local helpers
function Y = load_cuihua_data(mat_path, var_name)
    S = load(mat_path, var_name);
    Xcell = S.(var_name);
    if iscell(Xcell)
        X = cell2mat(Xcell);  % [time x variables]
    else
        X = Xcell;
    end
    Y = X.';  % [features x samples]
end

function x = omp_safe(D, y, sparsity)
    if exist('omp', 'file') == 2
        x = omp(D, y, sparsity);
    else
        x = omp_fallback(D, y, sparsity);
    end
end

function x = omp_fallback(D, y, sparsity)
    K = size(D, 2);
    x = zeros(K, 1);
    residual = y;
    idx_set = [];
    for s = 1:sparsity
        proj = D' * residual;
        [~, idx] = max(abs(proj));
        if any(idx_set == idx)
            break;
        end
        idx_set = [idx_set, idx];
        Ds = D(:, idx_set);
        xs = Ds \ y;
        residual = y - Ds * xs;
        if norm(residual) < 1e-6
            break;
        end
    end
    if ~isempty(idx_set)
        x(idx_set) = xs;
    end
end
