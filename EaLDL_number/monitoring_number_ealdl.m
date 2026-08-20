% EaLDL monitoring on number_data dataset (5 modes)
% Uses the final dictionary from EaLDL_learn_D_number.m and evaluates
% monitoring performance.
%
% Test data structure:
%   For each mode: [normal, fault] concatenated
%   Then all modes concatenated: M1 -> M2 -> M3 -> M4 -> M5
%
% Output: Overall FDR, FAR

clear; clc; close all;
rng(42);

fprintf('========== EaLDL Monitoring on number_data (5 modes) ==========\n');

%% Setup paths
this_dir = fileparts(mfilename('fullpath'));
results_dir = fullfile(this_dir, 'results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

%% Load dictionary
dict_file = fullfile(this_dir, 'D_final_number_ealdl.mat');
if exist(dict_file, 'file')
    S = load(dict_file, 'D_final');
    D_K = S.D_final;
    fprintf('Loaded final dictionary: %s\n', dict_file);
else
    fprintf('Dictionary not found, running EaLDL_learn_D_number.m...\n');
    run(fullfile(this_dir, 'EaLDL_learn_D_number.m'));
    S = load(dict_file, 'D_final');
    D_K = S.D_final;
end

fprintf('Dictionary size: %dx%d\n', size(D_K, 1), size(D_K, 2));

% Load results for parameters
results_file = fullfile(this_dir, 'ealdl_number_results.mat');
if exist(results_file, 'file')
    R = load(results_file, 'ealdl_number_results');
    params = R.ealdl_number_results.parameters;
    sparsity = params.T;
else
    sparsity = 4;  % default
end

fprintf('Sparsity level: %d\n', sparsity);

%% Locate data
data_root = fullfile(fileparts(this_dir), 'number_data');
if ~exist(data_root, 'dir')
    cwd = pwd;
    data_root = '';
    for up = 0:4
        base = cwd;
        for k = 1:up
            base = fileparts(base);
        end
        candidate = fullfile(base, 'number_data');
        if exist(candidate, 'dir')
            data_root = candidate;
            break;
        end
    end
end

if isempty(data_root) || ~exist(data_root, 'dir')
    error('monitoring_number_ealdl:DataNotFound', 'number_data directory not found.');
end
fprintf('Data root: %s\n\n', data_root);

all_modes = 5;

%% Build training set and estimate SPE limit
fprintf('Building training set and estimating SPE threshold...\n');

Y_train_all = [];
mu_modes = cell(all_modes, 1);
sigma_modes = cell(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(data_root, sprintf('mode%d_train.mat', m));
    [Y_m, mu_m, sigma_m] = load_number_data_with_stats(mat_path);
    Y_train_all = [Y_train_all, Y_m];
    mu_modes{m} = mu_m;
    sigma_modes{m} = sigma_m;
end

fprintf('Training set size: %dx%d (features x samples)\n', size(Y_train_all, 1), size(Y_train_all, 2));

% Compute SPE on training data
R_train = zeros(1, size(Y_train_all, 2));
for i = 1:size(Y_train_all, 2)
    y = Y_train_all(:, i);
    x = omp_simple(D_K, y, sparsity);
    R_train(i) = norm(y - D_K * x, 2)^2;
end

% KDE-based 99% control limit
alpha = 0.01;
[f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
idx_R = find(f_R >= 1 - alpha, 1, 'first');
R_limit = xi_R(idx_R);

fprintf('SPE control limit (99%%): %.6f\n\n', R_limit);

%% Monitoring: load test data for all modes
fprintf('Loading test data and monitoring...\n');

Y_test_all = [];
labels_all = [];  % 0 = normal, 1 = fault
mode_boundaries = zeros(all_modes, 1);  % end index of each mode

for m = 1:all_modes
    % Load normal test data
    mat_normal = fullfile(data_root, sprintf('mode%d_test_normal.mat', m));
    Y_normal = load_number_data_with_norm(mat_normal, mu_modes{m}, sigma_modes{m});

    % Load fault test data
    mat_fault = fullfile(data_root, sprintf('mode%d_test_fault.mat', m));
    Y_fault = load_number_data_with_norm(mat_fault, mu_modes{m}, sigma_modes{m});

    % Concatenate: [normal, fault]
    Y_mode = [Y_normal, Y_fault];
    labels_mode = [zeros(1, size(Y_normal, 2)), ones(1, size(Y_fault, 2))];

    Y_test_all = [Y_test_all, Y_mode];
    labels_all = [labels_all, labels_mode];

    mode_boundaries(m) = size(Y_test_all, 2);

    fprintf('  Mode %d: %d normal + %d fault = %d samples\n', ...
        m, size(Y_normal, 2), size(Y_fault, 2), size(Y_mode, 2));
end

fprintf('Total test samples: %d\n', size(Y_test_all, 2));

%% Compute SPE for all test samples
fprintf('\nComputing SPE statistics...\n');

R_test = zeros(1, size(Y_test_all, 2));
for i = 1:size(Y_test_all, 2)
    y = Y_test_all(:, i);
    x = omp_simple(D_K, y, sparsity);
    R_test(i) = norm(y - D_K * x, 2)^2;
end

%% Compute overall FDR and FAR
alarms = R_test > R_limit;

% Normal samples: labels == 0
idx_normal = (labels_all == 0);
n_normal = sum(idx_normal);
false_alarms = sum(alarms(idx_normal));
FAR = false_alarms / max(n_normal, 1);

% Fault samples: labels == 1
idx_fault = (labels_all == 1);
n_fault = sum(idx_fault);
true_detections = sum(alarms(idx_fault));
FDR = true_detections / max(n_fault, 1);

fprintf('\n========== Overall Results ==========\n');
fprintf('Normal samples: %d, False alarms: %d\n', n_normal, false_alarms);
fprintf('Fault samples: %d, True detections: %d\n', n_fault, true_detections);
fprintf('FAR (False Alarm Rate): %.4f\n', FAR);
fprintf('FDR (Fault Detection Rate): %.4f\n', FDR);

%% Plot monitoring curve
fprintf('\nGenerating monitoring plot...\n');

fig = figure('Position', [100 100 1600 600]);
xs = 1:numel(R_test);
p1=plot(xs, R_test, 'LineWidth', 1.5, 'Color', '#390099','DisplayName','Statistics');
hold on;
p2=yline(R_limit, '--', 'LineWidth', 2, 'Color', '#FF0054', 'DisplayName', 'Control Limit');

% Mark mode boundaries
ylims = ylim;
p3_boundary_added = false;
for m = 1:all_modes - 1
    if ~p3_boundary_added
        p3 = xline(mode_boundaries(m), 'k--', 'LineWidth', 1.5, 'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
        p3_boundary_added = true;
    else
        xline(mode_boundaries(m), 'k--', 'LineWidth', 1.5, 'Color', '#FFBD00');
    end
end

% Shade fault regions
start_idx = 1;
p4_added = false;
for m = 1:all_modes
    if m == 1
        mode_start = 1;
    else
        mode_start = mode_boundaries(m - 1) + 1;
    end
    mode_end = mode_boundaries(m);

    % Find where fault starts in this mode
    mode_labels = labels_all(mode_start:mode_end);
    fault_start_in_mode = find(mode_labels == 1, 1, 'first');
    if ~isempty(fault_start_in_mode)
        fault_start = mode_start + fault_start_in_mode - 1;
        if ~p4_added
            p4 = patch([fault_start mode_end mode_end fault_start], ...
                  [ylims(1) ylims(1) ylims(2) ylims(2)], ...
                  [255 84 0] / 255, 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
            p4_added = true;
        else
            patch([fault_start mode_end mode_end fault_start], ...
                  [ylims(1) ylims(1) ylims(2) ylims(2)], ...
                  [255 84 0] / 255, 'FaceAlpha', 0.15, 'EdgeColor', 'none');
        end
    end
end

xlabel('Samples');
ylabel('SPE');
title(sprintf('EaLDL:FDR=%.2f%%, FAR=%.2f%%', FDR*100, FAR*100),'FontSize',18,'FontName','Times New Roman','FontWeight','bold');
grid off;
legend([p1 p2 p4 p3]);

savefig(fig, fullfile(results_dir, 'ealdl_number_monitoring.fig'));
saveas(fig, fullfile(results_dir, 'ealdl_number_monitoring.png'));
fprintf('Monitoring plot saved.\n');

%% Save results
ealdl_monitoring_results = struct();
ealdl_monitoring_results.method = 'EaLDL_number';
ealdl_monitoring_results.R_limit = R_limit;
ealdl_monitoring_results.R_test = R_test;
ealdl_monitoring_results.labels = labels_all;
ealdl_monitoring_results.FDR = FDR;
ealdl_monitoring_results.FAR = FAR;
ealdl_monitoring_results.n_normal = n_normal;
ealdl_monitoring_results.n_fault = n_fault;
ealdl_monitoring_results.mode_boundaries = mode_boundaries;

save(fullfile(this_dir, 'ealdl_number_monitoring_results.mat'), 'ealdl_monitoring_results');

% Save summary to CSV
summary_table = table({'EaLDL_number'}, FDR, FAR, n_normal, n_fault, ...
    'VariableNames', {'Method', 'FDR', 'FAR', 'N_normal', 'N_fault'});
writetable(summary_table, fullfile(results_dir, 'FDR_FAR_summary_number.csv'));
fprintf('Results saved to: ealdl_number_monitoring_results.mat\n');

fprintf('\n========== EaLDL Monitoring Finished ==========\n');

%% Local helper functions
function [Y, mu, sigma] = load_number_data_with_stats(mat_path)
    S = load(mat_path);
    fields = fieldnames(S);
    X = S.(fields{1});

    % Ensure [features x samples]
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

    % Ensure [features x samples]
    if size(X, 1) > size(X, 2)
        X = X.';
    end

    Y = (X - mu) ./ sigma;
end

function x = omp_simple(D, y, sparsity)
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
