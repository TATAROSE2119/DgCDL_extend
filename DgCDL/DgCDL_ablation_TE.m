% DgCDL Ablation Study on TE Dataset (M1-M4)
% Core Component Ablation Experiment
%
% Variants:
%   1. DgCDL      - Full method (AAR + PSP)
%   2. w/o AAR   - Without Adaptive Atom Replacement
%   3. w/o PSP   - Without Principal Subspace Preservation (lambda=0)
%   4. w/o Both  - Without both mechanisms
%
% Data: TE_data (M1, M2, M3, M4)

clear; clc; close all;
rng(42);

fprintf('========== DgCDL Ablation Study on TE Dataset ==========\n');

%% 1. Hyperparameters
params.K        = 20;      % number of dictionary atoms
params.sparsity = 1;       % sparsity level for OMP
params.n_iter   = 30;      % K-SVD iterations
params.lambda   = 10;       % principal subspace regularization weight
params.energy_thresh = 0.90; % energy threshold for atom/subspace selection

long_len = 2000;           % training sequence length
all_modes = 3;             % M1, M2, M3

fprintf('Parameters:\n');
fprintf('  K        = %d (atoms)\n', params.K);
fprintf('  sparsity = %d\n', params.sparsity);
fprintf('  n_iter   = %d\n', params.n_iter);
fprintf('  lambda   = %.2f\n', params.lambda);
fprintf('  energy_thresh = %.2f\n', params.energy_thresh);
fprintf('  long_len = %d\n', long_len);

%% 2. Locate TE_data directory
this_dir = fileparts(mfilename('fullpath'));
te_root = fullfile(fileparts(this_dir), 'TE_data');

if ~exist(te_root, 'dir')
    % Search upwards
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
    error('DgCDL_ablation_TE:TEDataNotFound', 'TE_data directory not found.');
end
fprintf('TE_data root: %s\n\n', te_root);

%% 3. Load training data for all modes
fprintf('Loading training data (M1-M4, d00)...\n');

Y_train_all = cell(all_modes, 1);
mu_all = cell(all_modes, 1);
sigma_all = cell(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(te_root, sprintf('M%d', m), sprintf('m%dd00.mat', m));
    var_name = sprintf('m%dd00', m);
    [Y_train_all{m}, mu_all{m}, sigma_all{m}] = load_tep_data(mat_path, var_name, long_len);
    fprintf('  M%d: %dx%d (features x samples)\n', m, size(Y_train_all{m}, 1), size(Y_train_all{m}, 2));
end

[n_features, ~] = size(Y_train_all{1});

%% 4. Define ablation variants
variants = {'DgCDL', 'w/o_AAR', 'w/o_PSP', 'w/o_Both'};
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

    %% Modes 2-4: Incremental learning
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
        k_use = min(k_lock_new, k_after);
        if ~use_PSP
            % If PSP disabled, use energy threshold to determine k_lock_new
            [~, S_temp, ~] = svd(D_new, 'econ');
            sing_temp = diag(S_temp);
            energy_temp = cumsum(sing_temp.^2) / sum(sing_temp.^2);
            k_temp = find(energy_temp >= params.energy_thresh, 1, 'first');
            k_use = min(k_temp, k_after);
        end

        U_before_use = U_before(:, 1:k_use);
        U_after_use = U_after(:, 1:k_use);

        % PSD = arccos(sigma_min(U_before' * U_after))
        sv_min = min(svd(U_before_use' * U_after_use));
        sv_min = min(max(sv_min, -1), 1);  % Clamp to [-1, 1]
        psd = acos(sv_min) * 180 / pi;  % Convert to degrees
        PSD_list = [PSD_list; psd];

        fprintf('  NMSE: %.4f, PSD: %.4f deg\n', nmse, psd);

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

    fprintf('\n  Average NMSE: %.4f\n', mean(NMSE_list));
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
ablation_results.long_len = long_len;
ablation_results.all_modes = all_modes;
ablation_results.Y_train_all = Y_train_all;
ablation_results.mu_all = mu_all;
ablation_results.sigma_all = sigma_all;

save(fullfile(results_dir, 'DgCDL_ablation_results.mat'), 'ablation_results');
fprintf('  Ablation results saved to: ablation_results/DgCDL_ablation_results.mat\n');

% Print summary table
fprintf('\n========== Summary Table ==========\n');
fprintf('%-12s | %12s | %12s\n', 'Variant', 'Avg NMSE', 'Avg PSD (deg)');
fprintf('%s\n', repmat('-', 1, 42));
for v = 1:n_variants
    fprintf('%-12s | %12.4f | %12.4f\n', results(v).name, mean(results(v).NMSE), mean(results(v).PSD));
end

fprintf('\n========== DgCDL Ablation Training Finished ==========\n');

%% ==================== Helper Functions ====================

function [Y, mu_out, sigma_out] = load_tep_data(mat_path, var_name, long_len, mu_in, sigma_in)
    % Load TE .mat file and preprocess:
    % 1) delete columns 46, 50, 53:end
    % 2) truncate to first long_len samples
    % 3) standardize each variable
    % 4) output as [features x samples]

    S = load(mat_path, var_name);
    X = S.(var_name);  % [time x variables]

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    % Column deletion (matching Python preprocessing)
    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    % Time truncation
    X = X(1:long_len, :);

    % Standardization
    if nargin < 4 || isempty(mu_in) || nargin < 5 || isempty(sigma_in)
        mu_out = mean(X, 1);
        sigma_out = std(X, 0, 1);
    else
        mu_out = mu_in;
        sigma_out = sigma_in;
    end

    sigma_out(sigma_out < 1e-8) = 1e-8;
    X = (X - mu_out) ./ sigma_out;

    % [features x samples]
    Y = X.';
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
