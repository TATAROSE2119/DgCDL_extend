% DgCDL monitoring on number_data dataset (5 modes)
% Uses dictionaries from DgCDL_ablation_number.m and evaluates
% monitoring performance for ALL ablation variants.
%
% Variants:
%   1. DgCDL      - Full method (AAR + PSP)
%   2. w/o_AAR   - Without Adaptive Atom Replacement
%   3. w/o_PSP   - Without Principal Subspace Preservation
%   4. w/o_Both  - Without both mechanisms
%
% Test data structure:
%   For each mode: [normal, fault] concatenated
%   Then all modes concatenated: M1 -> M2 -> M3 -> M4 -> M5
%
% Output: Overall FDR, FAR for each variant

clear; clc; close all;
rng(42);

fprintf('========== DgCDL Ablation Monitoring on number_data (5 modes) ==========\n');

%% Setup paths
this_dir = fileparts(mfilename('fullpath'));
results_dir = fullfile(this_dir, 'results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

%% Load ablation results
ablation_file = fullfile(this_dir, 'ablation_results', 'DgCDL_ablation_number_results.mat');
if exist(ablation_file, 'file')
    S = load(ablation_file, 'ablation_results');
    ablation_results = S.ablation_results;
    sparsity = ablation_results.params.sparsity;
    fprintf('Loaded ablation results: %s\n', ablation_file);
else
    fprintf('Ablation results not found, running DgCDL_ablation_number.m...\n');
    run(fullfile(this_dir, 'DgCDL_ablation_number.m'));
    S = load(ablation_file, 'ablation_results');
    ablation_results = S.ablation_results;
    sparsity = ablation_results.params.sparsity;
end

variants = ablation_results.variants;
n_variants = numel(variants);
fprintf('Sparsity level: %d\n', sparsity);
fprintf('Number of variants: %d\n\n', n_variants);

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
    error('monitoring_number_dgcdl:DataNotFound', 'number_data directory not found.');
end
fprintf('Data root: %s\n\n', data_root);

all_modes = 5;

%% Load training data
fprintf('Loading training data...\n');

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

%% Load test data
fprintf('Loading test data...\n');

Y_test_all = [];
labels_all = [];  % 0 = normal, 1 = fault
mode_boundaries = zeros(all_modes, 1);

for m = 1:all_modes
    mat_normal = fullfile(data_root, sprintf('mode%d_test_normal.mat', m));
    Y_normal = load_number_data_with_norm(mat_normal, mu_modes{m}, sigma_modes{m});

    mat_fault = fullfile(data_root, sprintf('mode%d_test_fault.mat', m));
    Y_fault = load_number_data_with_norm(mat_fault, mu_modes{m}, sigma_modes{m});

    Y_mode = [Y_normal, Y_fault];
    labels_mode = [zeros(1, size(Y_normal, 2)), ones(1, size(Y_fault, 2))];

    Y_test_all = [Y_test_all, Y_mode];
    labels_all = [labels_all, labels_mode];

    mode_boundaries(m) = size(Y_test_all, 2);

    fprintf('  Mode %d: %d normal + %d fault = %d samples\n', ...
        m, size(Y_normal, 2), size(Y_fault, 2), size(Y_mode, 2));
end

fprintf('Total test samples: %d\n\n', size(Y_test_all, 2));

%% Monitoring for each variant
FDR_all = zeros(n_variants, 1);
FAR_all = zeros(n_variants, 1);
R_limit_all = zeros(n_variants, 1);

idx_normal = (labels_all == 0);
idx_fault = (labels_all == 1);
n_normal = sum(idx_normal);
n_fault = sum(idx_fault);

for v = 1:n_variants
    variant_name = variants{v};
    fprintf('========== Monitoring Variant: %s ==========\n', variant_name);

    D_K = ablation_results.results(v).D_final;
    fprintf('Dictionary size: %dx%d\n', size(D_K, 1), size(D_K, 2));

    %% Compute SPE on training data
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
    R_limit_all(v) = R_limit;

    fprintf('SPE control limit (99%%): %.6f\n', R_limit);

    %% Compute SPE on test data
    R_test = zeros(1, size(Y_test_all, 2));
    for i = 1:size(Y_test_all, 2)
        y = Y_test_all(:, i);
        x = omp_simple(D_K, y, sparsity);
        R_test(i) = norm(y - D_K * x, 2)^2;
    end

    %% Compute FDR and FAR
    alarms = R_test > R_limit;

    false_alarms = sum(alarms(idx_normal));
    FAR = false_alarms / max(n_normal, 1);
    FAR_all(v) = FAR;

    true_detections = sum(alarms(idx_fault));
    FDR = true_detections / max(n_fault, 1);
    FDR_all(v) = FDR;

    fprintf('FDR: %.4f, FAR: %.4f\n', FDR, FAR);

    %% Plot monitoring curve
    fig = figure('Position', [100 100 1600 600]);
    xs = 1:numel(R_test);
    p1 = plot(xs, R_test, 'LineWidth', 1.5, 'Color', '#390099', 'DisplayName', 'Statistics');
    hold on;
    p2 = yline(R_limit, '--', 'LineWidth', 2, 'Color', '#FF0054', 'DisplayName', 'Control Limit');

    ylims = ylim;

    % Mode boundaries
    p3 = [];
    for m = 1:all_modes - 1
        p3 = xline(mode_boundaries(m), '--', 'LineWidth', 1.5, 'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
    end

    % Shade fault regions
    p4 = [];
    for m = 1:all_modes
        if m == 1
            mode_start = 1;
        else
            mode_start = mode_boundaries(m - 1) + 1;
        end
        mode_end = mode_boundaries(m);

        mode_labels = labels_all(mode_start:mode_end);
        fault_start_in_mode = find(mode_labels == 1, 1, 'first');
        if ~isempty(fault_start_in_mode)
            fault_start = mode_start + fault_start_in_mode - 1;
            p4 = patch([fault_start mode_end mode_end fault_start], ...
                  [ylims(1) ylims(1) ylims(2) ylims(2)], ...
                  [255 84 0] / 255, 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
        end
    end

    xlabel('Samples');
    ylabel('SPE');
    title(sprintf('%s: FDR=%.2f%%, FAR=%.2f%%', variant_name, FDR*100, FAR*100),'FontSize',18,'FontName','Times New Roman','FontWeight','bold');
    grid off;

    % Build legend
    legend_items = [p1 p2];
    if ~isempty(p4)
        legend_items = [legend_items p4];
    end
    if ~isempty(p3)
        legend_items = [legend_items p3];
    end
    legend(legend_items, 'Location', 'northeast');

    % Save figure
    safe_name = strrep(variant_name, '/', '_');
    savefig(fig, fullfile(results_dir, sprintf('dgcdl_%s_monitoring.fig', safe_name)));
    saveas(fig, fullfile(results_dir, sprintf('dgcdl_%s_monitoring.png', safe_name)));
    fprintf('Monitoring plot saved: dgcdl_%s_monitoring.png\n\n', safe_name);
end

%% Summary
fprintf('========== Summary ==========\n');
fprintf('%-12s | %8s | %8s\n', 'Variant', 'FDR', 'FAR');
fprintf('%s\n', repmat('-', 1, 34));
for v = 1:n_variants
    fprintf('%-12s | %8.4f | %8.4f\n', variants{v}, FDR_all(v), FAR_all(v));
end

%% Save results
monitoring_results = struct();
monitoring_results.variants = variants;
monitoring_results.FDR = FDR_all;
monitoring_results.FAR = FAR_all;
monitoring_results.R_limit = R_limit_all;
monitoring_results.n_normal = n_normal;
monitoring_results.n_fault = n_fault;
monitoring_results.mode_boundaries = mode_boundaries;

save(fullfile(this_dir, 'dgcdl_number_monitoring_results.mat'), 'monitoring_results');

% Save summary to CSV
summary_table = table(variants', FDR_all, FAR_all, ...
    'VariableNames', {'Variant', 'FDR', 'FAR'});
writetable(summary_table, fullfile(results_dir, 'FDR_FAR_ablation_summary.csv'));
fprintf('\nResults saved to: dgcdl_number_monitoring_results.mat\n');
fprintf('Summary saved to: results/FDR_FAR_ablation_summary.csv\n');

fprintf('\n========== DgCDL Ablation Monitoring Finished ==========\n');

%% Local helper functions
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
