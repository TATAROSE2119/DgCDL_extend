% GILDL dictionary learning on Cuihua dataset (M1-M3)
% Adapts GILDL method to cuihua data with same preprocessing
%
% Data: data_selected_F1.mat, data_selected_F2.mat, data_selected_F3.mat

clear; clc; close all;
rng(42);

fprintf('========== GILDL on Cuihua dataset (M1-M3) ==========\n');

%% Hyper-parameters
all_modes     = 3;      % M1, M2, M3
n_atoms       = 140;     % number of dictionary atoms
sparsity      = 2;      % OMP sparsity
iter_KSVD     = 20;     % K-SVD iterations for Mode 1
iter_gildl    = 20;     % Lifelong updates for Modes 2-3
lambdaProtect = 1e-9;   % protection weight lambda_s
eps_norm      = 1e-8;   % numerical stabilizer
zeta          = 1e-2;   % zeta in weight calculation

fprintf('Parameters:\n');
fprintf('  all_modes     = %d\n', all_modes);
fprintf('  n_atoms       = %d\n', n_atoms);
fprintf('  sparsity      = %d\n', sparsity);
fprintf('  iter_KSVD     = %d\n', iter_KSVD);
fprintf('  iter_gildl    = %d\n', iter_gildl);
fprintf('  lambdaProtect = %.2e\n', lambdaProtect);

Dictionary_history = cell(all_modes, 1);  % per-mode dictionary
Ws = zeros(n_atoms);                      % weight matrix, starts at W1 = 0

%% Locate cuihua data directory
this_dir = fileparts(mfilename('fullpath'));
if isempty(this_dir)
    this_dir = pwd;
end

% Data is in DgCDL/cuihua directory
data_dir = fullfile(fileparts(this_dir), 'DgCDL', 'cuihua');
if ~exist(data_dir, 'dir')
    % Try alternative path
    data_dir = fullfile(fileparts(fileparts(this_dir)), 'DgCDL', 'cuihua');
end
if ~exist(data_dir, 'dir')
    error('Cannot find cuihua data directory.');
end
fprintf('Data directory: %s\n', data_dir);

%% Load training data for all modes
fprintf('\nLoading training data...\n');

Y_train_all = cell(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(data_dir, sprintf('data_selected_F%d.mat', m));
    S = load(mat_path, 'data_selected');
    data = S.data_selected;

    % Handle cell array format
    if iscell(data)
        data = cell2mat(data);
    end

    % Ensure [features x samples] format
    if size(data, 1) > size(data, 2)
        data = data';
    end

    Y_train_all{m} = data;
    fprintf('  M%d: %dx%d (features x samples)\n', m, size(data, 1), size(data, 2));
end

[n_features, ~] = size(Y_train_all{1});
fprintf('  Feature dimension: %d\n', n_features);

%% Mode 1: K-SVD training
fprintf('\n=== Mode 1: K-SVD training ===\n');

Y1 = Y_train_all{1};

% Random initialization and column normalization
D0 = randn(n_features, n_atoms);
D0 = D0 ./ vecnorm(D0);

% K-SVD dictionary learning
[Dict1, ~] = ksvd_simple(Y1, D0, sparsity, iter_KSVD);

Dictionary_history{1} = Dict1;
D_prev = Dict1;

% Compute W1 (unit-contribution approximation)
omega_1  = ones(n_atoms, 1);
w_tilde1 = omega_1 ./ (vecnorm(Dict1 - D0).^2 + zeta);
Ws = lambdaProtect * diag(w_tilde1);
fprintf('  W1 computed (max diag = %.2e)\n', max(diag(Ws)));

%% Modes 2 and 3: Lifelong GILDL updates
for s = 2:all_modes
    fprintf('\n=== Mode %d: Lifelong update ===\n', s);

    Y_new = Y_train_all{s};
    [~, N] = size(Y_new);

    fprintf('  M%d training size: %dx%d (features x samples)\n', ...
            s, size(Y_new, 1), size(Y_new, 2));

    D = D_prev;
    omega_s = zeros(n_atoms, 1);

    for it = 1:iter_gildl
        % 1) OMP coding
        X = zeros(n_atoms, N);
        for j = 1:N
            X(:, j) = omp(D, Y_new(:, j), sparsity);
        end

        % 2) Closed-form global update (Eq. 4-style)
        D_old = D;
        M_mat = X * X' + Ws + eps_norm * eye(n_atoms);
        D = (D_prev * Ws + Y_new * X') / M_mat;

        % column normalization
        nrm = vecnorm(D);
        nrm(nrm < 1e-12) = 1;
        D = D ./ nrm;

        % 3) Accumulate loss reduction
        L_before = norm(Y_new - D_old * X, 'fro')^2;
        L_after  = norm(Y_new - D * X, 'fro')^2;
        deltaL   = max(L_before - L_after, 0);
        omega_s  = omega_s + deltaL;

        if mod(it, 10) == 0 || it == iter_gildl
            fprintf('    Iter %2d: L_before=%.4e, L_after=%.4e\n', it, L_before, L_after);
        end
    end

    % 4) Update weights Ws
    w_tilde = omega_s ./ (vecnorm(D - D_prev).^2 + zeta);
    Ws = Ws + lambdaProtect * diag(w_tilde);

    Dictionary_history{s} = D;
    D_prev = D;

    fprintf('  Mode %d finished. max diag(Ws) = %.2e\n', s, max(diag(Ws)));
end

%% Save final dictionary and history
fprintf('\nSaving GILDL-Cuihua dictionaries...\n');

Dlast_cuihua_GILDL = D_prev;
save('Dlast_cuihua_GILDL.mat', 'Dlast_cuihua_GILDL');

gildl_cuihua_results = struct();
gildl_cuihua_results.method = 'GILDL_Cuihua';
gildl_cuihua_results.Dictionary_history = Dictionary_history;
gildl_cuihua_results.Ws = Ws;
gildl_cuihua_results.D_final = D_prev;
gildl_cuihua_results.parameters = struct( ...
    'all_modes',     all_modes, ...
    'n_atoms',       n_atoms, ...
    'sparsity',      sparsity, ...
    'iter_KSVD',     iter_KSVD, ...
    'iter_gildl',    iter_gildl, ...
    'lambdaProtect', lambdaProtect, ...
    'eps_norm',      eps_norm, ...
    'zeta',          zeta);

save('gildl_cuihua_results.mat', 'gildl_cuihua_results');

fprintf('  Final dictionary saved to : Dlast_cuihua_GILDL.mat\n');
fprintf('  Full results saved to     : gildl_cuihua_results.mat\n');

%% Analysis: NMSE and PSD calculation
fprintf('\n========== Analysis ==========\n');

NMSE_history = zeros(all_modes - 1, 1);
PSD_history = zeros(all_modes - 1, 1);
epsilon = 1e-8;
energy_thresh = 0.90;

for i = 2:all_modes
    D_prev_i = Dictionary_history{i - 1};
    D_curr = Dictionary_history{i};

    % NMSE: Normalized Mean Square Error (atom drift)
    deltaD = D_curr - D_prev_i;
    NMSE_history(i - 1) = mean(mean((deltaD.^2) ./ (D_prev_i.^2 + epsilon)));

    % PSD: Principal Subspace Deviation
    [U_prev, S_prev, ~] = svd(D_prev_i, 'econ');
    sing_prev = diag(S_prev);
    energy_prev = cumsum(sing_prev.^2) / sum(sing_prev.^2);
    k_prev = find(energy_prev >= energy_thresh, 1, 'first');
    if isempty(k_prev), k_prev = size(U_prev, 2); end

    [U_curr, S_curr, ~] = svd(D_curr, 'econ');
    sing_curr = diag(S_curr);
    energy_curr = cumsum(sing_curr.^2) / sum(sing_curr.^2);
    k_curr = find(energy_curr >= energy_thresh, 1, 'first');
    if isempty(k_curr), k_curr = size(U_curr, 2); end

    k_use = min(k_prev, k_curr);
    U_prev_use = U_prev(:, 1:k_use);
    U_curr_use = U_curr(:, 1:k_use);

    sv_min = min(svd(U_prev_use' * U_curr_use));
    sv_min = min(max(sv_min, -1), 1);
    PSD_history(i - 1) = acos(sv_min) * 180 / pi;

    fprintf('  M%d -> M%d: NMSE = %.6f, PSD = %.4f deg\n', i - 1, i, NMSE_history(i - 1), PSD_history(i - 1));
end

% Save NMSE and PSD to results
gildl_cuihua_results.NMSE_history = NMSE_history;
gildl_cuihua_results.PSD_history = PSD_history;
gildl_cuihua_results.avg_NMSE = mean(NMSE_history);
gildl_cuihua_results.avg_PSD = mean(PSD_history);
save('gildl_cuihua_results.mat', 'gildl_cuihua_results');

fprintf('\nGILDL learning on Cuihua dataset finished.\n');
fprintf('Average NMSE: %.6f\n', mean(NMSE_history));
fprintf('Average PSD: %.4f deg\n', mean(PSD_history));

%% ==================== Helper Functions ====================

function [D, X] = ksvd_simple(Y, D_init, sparsity, n_iter)
    D = D_init;
    [m, K] = size(D);
    N = size(Y, 2);

    for iter = 1:n_iter
        X = zeros(K, N);
        for n = 1:N
            X(:, n) = omp(D, Y(:, n), sparsity);
        end

        for k = 1:K
            idx = find(X(k, :) ~= 0);
            if isempty(idx)
                continue;
            end

            D(:, k) = 0;
            E_k = Y(:, idx) - D * X(:, idx);

            [U, S, V] = svd(E_k, 'econ');
            D(:, k) = U(:, 1);
            X(k, idx) = S(1, 1) * V(:, 1)';
        end

        for k = 1:K
            nrm = norm(D(:, k));
            if nrm > 1e-8
                D(:, k) = D(:, k) / nrm;
            end
        end
    end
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
