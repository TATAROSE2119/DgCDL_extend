% DgCDL Ablation Study on number_data Dataset (5 modes)
% Core Component Ablation Experiment
%
% Variants:
%   1. DgCDL      - Full method (AAR + PSP)
%   2. w/o AAR   - Without Adaptive Atom Replacement
%   3. w/o PSP   - Without Principal Subspace Preservation (lambda=0)
%   4. w/o Both  - Without both mechanisms
%
% Data: number_data (mode1 - mode5)

clear; clc; close all;
rng(42);

fprintf('========== DgCDL Ablation Study on number_data Dataset ==========\n');

%% 1. Hyperparameters
params.K        = 16;      % number of dictionary atoms
params.sparsity = 3;       % sparsity level for OMP
params.n_iter   = 50;      % K-SVD iterations
params.lambda   = 1;      % principal subspace regularization weight
params.energy_thresh = 0.90; % energy threshold for atom/subspace selection

all_modes = 5;             % 5 modes in number_data

fprintf('Parameters:\n');
fprintf('  K        = %d (atoms)\n', params.K);
fprintf('  sparsity = %d\n', params.sparsity);
fprintf('  n_iter   = %d\n', params.n_iter);
fprintf('  lambda   = %.2f\n', params.lambda);
fprintf('  energy_thresh = %.2f\n', params.energy_thresh);

%% 2. Locate number_data directory
this_dir = fileparts(mfilename('fullpath'));
data_root = fullfile(fileparts(this_dir), 'number_data');

if ~exist(data_root, 'dir')
    % Search upwards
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
    error('DgCDL_ablation_number:DataNotFound', 'number_data directory not found.');
end
fprintf('Data root: %s\n\n', data_root);

%% 3. Load training data for all modes
fprintf('Loading training data (mode1 - mode5)...\n');

Y_train_all = cell(all_modes, 1);
mu_all = cell(all_modes, 1);
sigma_all = cell(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(data_root, sprintf('mode%d_train.mat', m));
    [Y_train_all{m}, mu_all{m}, sigma_all{m}] = load_number_data(mat_path);
    fprintf('  Mode %d: %dx%d (features x samples)\n', m, size(Y_train_all{m}, 1), size(Y_train_all{m}, 2));
end

[n_features, ~] = size(Y_train_all{1});

%% 4. Define ablation variants
variants = {'DgCDL', 'w/o_{AAR}', 'w/o_{PSP}', 'w/o_{Both}'};
n_variants = numel(variants);

% Store results for each variant
results = struct();
for v = 1:n_variants
    results(v).name = variants{v};
    results(v).Dictionary_history = cell(all_modes, 1);
    results(v).NMSE = [];
    results(v).PSD = [];
end

%% 5. Train dictionaries for each variant
for v = 1:n_variants
    variant_name = variants{v};
    fprintf('\n========== Training Variant: %s ==========\n', variant_name);

    % Determine which components are enabled
    use_AAR = true;  % Adaptive Atom Replacement
    use_PSP = true;  % Principal Subspace Preservation

    switch variant_name
        case 'DgCDL'
            use_AAR = true;
            use_PSP = true;
        case 'w/o_AAR'
            use_AAR = false;
            use_PSP = true;
        case 'w/o_PSP'
            use_AAR = true;
            use_PSP = false;
        case 'w/o_Both'
            use_AAR = false;
            use_PSP = false;
    end

    fprintf('  use_AAR = %d, use_PSP = %d\n', use_AAR, use_PSP);

    % Initialize storage
    Dictionary_history = cell(all_modes, 1);
    NMSE_list = [];
    PSD_list = [];

    %% Mode 1: Initial dictionary learning with K-SVD
    fprintf('\n--- Mode 1: Initial K-SVD training ---\n');
    Y1 = Y_train_all{1};

    % Random initialization
    D_init = randn(n_features, params.K);
    for k = 1:params.K
        D_init(:, k) = D_init(:, k) / norm(D_init(:, k));
    end

    % K-SVD training
    [D1, ~] = ksvd_simple(Y1, D_init, params.sparsity, params.n_iter);
    Dictionary_history{1} = D1;

    % SVD decomposition for principal subspace
    [U1, S1, ~] = svd(D1, 'econ');
    sing_vals = diag(S1);
    energy = cumsum(sing_vals.^2) / sum(sing_vals.^2);
    k_locked = find(energy >= params.energy_thresh, 1, 'first');
    U_locked = U1(:, 1:k_locked);

    fprintf('  Dict size: %dx%d, locked subspace dim: %d\n', size(D1, 1), size(D1, 2), k_locked);

    D_prev = D1;
    U_locked_prev = U_locked;

    %% Modes 2-5: Incremental learning
    for mode = 2:all_modes
        fprintf('\n--- Mode %d: Incremental learning ---\n', mode);
        Y_new = Y_train_all{mode};

        % Train new dictionary on current mode data
        D_init_new = randn(n_features, params.K);
        for k = 1:params.K
            D_init_new(:, k) = D_init_new(:, k) / norm(D_init_new(:, k));
        end
        [D_new, ~] = ksvd_simple(Y_new, D_init_new, params.sparsity, 30);

        % SVD of previous dictionary
        [Uo, So, Vo] = svd(D_prev, 'econ');
        S_diag = diag(So);

        % Calculate IMP scores for previous dictionary atoms
        V_weight_old = sum(abs(Vo) .* S_diag', 2);  % IMP_j = sum(sigma_i * |V_ji|)
        [~, idx_old] = sort(V_weight_old, 'descend');
        V_weight_sorted = V_weight_old(idx_old);
        energy_cum = cumsum(V_weight_sorted) / sum(V_weight_sorted);
        k_important_old = find(energy_cum >= params.energy_thresh, 1, 'first');
        imp_idx_old = idx_old(1:k_important_old);
        unimp_idx_old = idx_old(k_important_old+1:end);

        % SVD of new dictionary
        [~, Sn, Vn] = svd(D_new, 'econ');
        Sn_diag = diag(Sn);
        V_weight_new = sum(abs(Vn) .* Sn_diag', 2);
        [~, idx_new] = sort(V_weight_new, 'descend');
        V_weight_sorted_new = V_weight_new(idx_new);
        energy_cum_new = cumsum(V_weight_sorted_new) / sum(V_weight_sorted_new);
        k_important_new = find(energy_cum_new >= params.energy_thresh, 1, 'first');
        imp_idx_new = idx_new(1:k_important_new);

        %% Adaptive Atom Replacement (AAR)
        if use_AAR
            % Replace unimportant atoms in D_prev with important atoms from D_new
            D_fused = D_prev;
            replace_cnt = min(numel(imp_idx_new), numel(unimp_idx_old));
            if replace_cnt > 0
                D_fused(:, unimp_idx_old(1:replace_cnt)) = D_new(:, imp_idx_new(1:replace_cnt));
            end
            fprintf('  AAR: Replaced %d atoms\n', replace_cnt);
        else
            % Without AAR: directly use previous dictionary as initialization
            D_fused = D_prev;
            fprintf('  AAR: Disabled (using D_prev directly)\n');
        end

        %% Principal Subspace Preservation (PSP)
        % Get sparse coding
        X = zeros(params.K, size(Y_new, 2));
        for n = 1:size(Y_new, 2)
            X(:, n) = omp(D_fused, Y_new(:, n), params.sparsity);
        end

        if use_PSP
            % Calculate principal subspace of D_new for locking
            [U_new, S_new, ~] = svd(D_new, 'econ');
            sing_new = diag(S_new);
            energy_new = cumsum(sing_new.^2) / sum(sing_new.^2);
            k_lock_new = find(energy_new >= params.energy_thresh, 1, 'first');
            U_lock = U_new(:, 1:k_lock_new);
            P_lock = U_lock * U_lock';

            % Solve Sylvester equation with regularization
            % min ||Y - DX||^2 + lambda * ||P_lock(D - D_fused)||^2
            A = params.lambda * (P_lock' * P_lock);
            B = X * X';
            C = params.lambda * (P_lock' * P_lock) * D_fused + Y_new * X';
            D_fused = sylvester(A, B, C);

            fprintf('  PSP: Enabled (lambda=%.2f, locked dim=%d)\n', params.lambda, k_lock_new);
        else
            % Without PSP: just solve least squares without regularization
            % min ||Y - DX||^2  =>  D = Y * X' * inv(X * X')
            D_fused = Y_new * X' / (X * X' + 1e-6 * eye(params.K));
            fprintf('  PSP: Disabled (no regularization)\n');
        end

        % Normalize dictionary atoms
        for k = 1:params.K
            if norm(D_fused(:, k)) > 1e-8
                D_fused(:, k) = D_fused(:, k) / norm(D_fused(:, k));
            end
        end

        %% Calculate NMSE and PSD metrics
        % NMSE: Normalized Mean Square Error (atom drift)
        epsilon = 1e-8;
        nmse = mean(mean((D_fused - D_prev).^2 ./ (D_prev.^2 + epsilon)));
        NMSE_list = [NMSE_list; nmse];

        % PSD: Principal Subspace Deviation
        [U_after, S_after, ~] = svd(D_fused, 'econ');
        sing_after = diag(S_after);
        energy_after = cumsum(sing_after.^2) / sum(sing_after.^2);
        k_after = find(energy_after >= params.energy_thresh, 1, 'first');

        % Get principal subspaces for comparison
        [U_before, ~, ~] = svd(D_new, 'econ');
        k_lock_new_temp = k_lock_new;
        if ~use_PSP
            % If PSP disabled, use energy threshold to determine k_lock_new
            [~, S_temp, ~] = svd(D_new, 'econ');
            sing_temp = diag(S_temp);
            energy_temp = cumsum(sing_temp.^2) / sum(sing_temp.^2);
            k_lock_new_temp = find(energy_temp >= params.energy_thresh, 1, 'first');
        end
        k_use = min(k_lock_new_temp, k_after);

        U_before_use = U_before(:, 1:k_use);
        U_after_use = U_after(:, 1:k_use);

        % PSD = arccos(sigma_min(U_before' * U_after))
        sv_min = min(svd(U_before_use' * U_after_use));
        sv_min = min(max(sv_min, -1), 1);  % Clamp to [-1, 1]
        psd = acos(sv_min) * 180 / pi;  % Convert to degrees
        PSD_list = [PSD_list; psd];

        fprintf('  NMSE: %.6f, PSD: %.4f deg\n', nmse, psd);

        % Update for next iteration
        Dictionary_history{mode} = D_fused;
        D_prev = D_fused;
        U_locked_prev = U_after(:, 1:k_after);
    end

    % Store results
    results(v).Dictionary_history = Dictionary_history;
    results(v).NMSE = NMSE_list;
    results(v).PSD = PSD_list;
    results(v).D_final = D_fused;

    fprintf('\n  Average NMSE: %.6f\n', mean(NMSE_list));
    fprintf('  Average PSD: %.4f deg\n', mean(PSD_list));
end

%% 6. Save results
fprintf('\n========== Saving Results ==========\n');

% Create results directory
results_dir = fullfile(this_dir, 'ablation_results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

% Save ablation results
ablation_results = struct();
ablation_results.variants = variants;
ablation_results.results = results;
ablation_results.params = params;
ablation_results.all_modes = all_modes;
ablation_results.Y_train_all = Y_train_all;
ablation_results.mu_all = mu_all;
ablation_results.sigma_all = sigma_all;

save(fullfile(results_dir, 'DgCDL_ablation_number_results.mat'), 'ablation_results');
fprintf('  Ablation results saved to: ablation_results/DgCDL_ablation_number_results.mat\n');

% Save NMSE/PSD to CSV
nmse_psd_data = [];
for v = 1:n_variants
    for i = 1:length(results(v).NMSE)
        nmse_psd_data = [nmse_psd_data; v, i+1, results(v).NMSE(i), results(v).PSD(i)];
    end
end
nmse_psd_table = array2table(nmse_psd_data, 'VariableNames', {'Variant_ID', 'Target_Mode', 'NMSE', 'PSD_deg'});
nmse_psd_table.Variant = variants(nmse_psd_table.Variant_ID)';
nmse_psd_table = movevars(nmse_psd_table, 'Variant', 'Before', 'Variant_ID');
nmse_psd_table.Variant_ID = [];
writetable(nmse_psd_table, fullfile(results_dir, 'NMSE_PSD_ablation_number.csv'));
fprintf('  NMSE/PSD table saved to: ablation_results/NMSE_PSD_ablation_number.csv\n');

% Print summary table
fprintf('\n========== Summary Table ==========\n');
fprintf('%-12s | %12s | %12s\n', 'Variant', 'Avg NMSE', 'Avg PSD (deg)');
fprintf('%s\n', repmat('-', 1, 42));
for v = 1:n_variants
    fprintf('%-12s | %12.6f | %12.4f\n', results(v).name, mean(results(v).NMSE), mean(results(v).PSD));
end

% Save summary to CSV
summary_table = table(variants', zeros(n_variants, 1), zeros(n_variants, 1), ...
    'VariableNames', {'Variant', 'Avg_NMSE', 'Avg_PSD_deg'});
for v = 1:n_variants
    summary_table.Avg_NMSE(v) = mean(results(v).NMSE);
    summary_table.Avg_PSD_deg(v) = mean(results(v).PSD);
end
writetable(summary_table, fullfile(results_dir, 'ablation_summary_number.csv'));
fprintf('  Summary saved to: ablation_results/ablation_summary_number.csv\n');

fprintf('\n========== DgCDL Ablation on number_data Finished ==========\n');

%% ==================== Helper Functions ====================

function [Y, mu_out, sigma_out] = load_number_data(mat_path)
    % Load number_data .mat file
    % Assumes data is stored as [samples x features] or [features x samples]
    % Output: [features x samples]

    S = load(mat_path);
    fields = fieldnames(S);
    X = S.(fields{1});

    % Ensure [features x samples] format
    % Typically training data is [samples x features], so transpose if needed
    if size(X, 1) > size(X, 2)
        X = X.';  % Transpose to [features x samples]
    end

    % Standardize each feature (row)
    mu_out = mean(X, 2);
    sigma_out = std(X, 0, 2);
    sigma_out(sigma_out < 1e-8) = 1e-8;
    Y = (X - mu_out) ./ sigma_out;
end

function [D, X] = ksvd_simple(Y, D_init, sparsity, n_iter)
    % Simple K-SVD implementation
    % Y: [m x N] data matrix
    % D_init: [m x K] initial dictionary
    % sparsity: sparsity level
    % n_iter: number of iterations

    D = D_init;
    [m, K] = size(D);
    N = size(Y, 2);

    for iter = 1:n_iter
        % Sparse coding stage (OMP)
        X = zeros(K, N);
        for n = 1:N
            X(:, n) = omp(D, Y(:, n), sparsity);
        end

        % Dictionary update stage
        for k = 1:K
            % Find samples that use atom k
            idx = find(X(k, :) ~= 0);
            if isempty(idx)
                continue;
            end

            % Compute residual without atom k
            D(:, k) = 0;
            E_k = Y(:, idx) - D * X(:, idx);

            % SVD to update atom k
            [U, S, V] = svd(E_k, 'econ');
            D(:, k) = U(:, 1);
            X(k, idx) = S(1, 1) * V(:, 1)';
        end

        % Normalize atoms
        for k = 1:K
            nrm = norm(D(:, k));
            if nrm > 1e-8
                D(:, k) = D(:, k) / nrm;
            end
        end
    end
end

function x = omp(D, y, sparsity)
    % Orthogonal Matching Pursuit
    % D: [m x K] dictionary
    % y: [m x 1] signal
    % sparsity: maximum number of atoms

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
