% GILDL dictionary learning on TE dataset (M1-M3, d00)
% Adapts GILDL/cuihua_learn_D.m to TE_data with the same
% preprocessing as DMCDL_learn_D_TE.m:
%   - delete columns 46, 50, 53:end
%   - keep first 3000 samples
%   - standardize each variable (zero mean, unit std)

clear; clc; close all;
rng(42);

fprintf('========== GILDL on TE dataset (M1-M3, d00) ==========\n');

%% Hyper-parameters (follow cuihua_learn_D.m)
all_modes     = 3;      % M1, M2, M3
n_atoms       = 54;     % number of dictionary atoms
sparsity      = 3;      % OMP sparsity
iter_KSVD     = 50;     % K-SVD iterations for Mode 1
iter_gildl    = 30;     % Lifelong updates for Modes 2-3
lambdaProtect = 1e-9;   % protection weight lambda_s
eps_norm      = 1e-8;   % numerical stabilizer
zeta          = 1e-2;   % zeta in weight calculation
long_len      = 3000;   % TE sequence length used for training

fprintf('Parameters:\n');
fprintf('  all_modes     = %d\n', all_modes);
fprintf('  n_atoms       = %d\n', n_atoms);
fprintf('  sparsity      = %d\n', sparsity);
fprintf('  iter_KSVD     = %d\n', iter_KSVD);
fprintf('  iter_gildl    = %d\n', iter_gildl);
fprintf('  lambdaProtect = %.2e\n', lambdaProtect);

Dictionary_history = cell(all_modes, 1);  % per-mode dictionary
Ws = zeros(n_atoms);                      % weight matrix, starts at W1 = 0

%% Locate TE_data root (search upwards from current folder)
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
if isempty(te_root)
    error('GILDL_learn_D_TE:TEDataNotFound', ...
          'Cannot find TE_data directory (searched up to 4 levels).');
end
fprintf('TE_data root: %s\n', te_root);

%% Mode 1: K-SVD training on M1 d00
fprintf('\n=== Mode 1: K-SVD on M1 d00 ===\n');

mat_M1_00 = fullfile(te_root, 'M1', 'm1d00.mat');
Y1 = load_tep_data(mat_M1_00, 'm1d00', long_len);  % [features x samples]
[m, ~] = size(Y1);

fprintf('  M1 training size: %dx%d (features x samples)\n', size(Y1,1), size(Y1,2));

% Random initialization and column normalization
D0 = randn(m, n_atoms);
D0 = D0 ./ vecnorm(D0);

% K-SVD dictionary learning
if exist('ksvd_simple', 'file') == 2
    [Dict1, ~] = ksvd_simple(Y1, D0, sparsity, iter_KSVD);
else
    warning('ksvd_simple not found, using simple_dict_learning as fallback.');
    Dict1 = simple_dict_learning(Y1, D0, sparsity, iter_KSVD);
end

Dictionary_history{1} = Dict1;
D_prev = Dict1;

% Compute W1 (unit-contribution approximation)
omega_1  = ones(n_atoms, 1);
w_tilde1 = omega_1 ./ (vecnorm(Dict1 - D0).^2 + zeta);
Ws = lambdaProtect * diag(w_tilde1);
fprintf('  W1 computed (max diag = %.2e)\n', max(diag(Ws)));

%% Modes 2 and 3: Lifelong GILDL updates on M2/M3 d00
for s = 2:all_modes
    fprintf('\n=== Mode %d: Lifelong update on M%d d00 ===\n', s, s);

    switch s
        case 2
            var_name = 'm2d00';
            mat_path = fullfile(te_root, 'M2', 'm2d00.mat');
        case 3
            var_name = 'm3d00';
            mat_path = fullfile(te_root, 'M3', 'm3d00.mat');
        otherwise
            error('Unexpected mode index s = %d', s);
    end

    Y_new = load_tep_data(mat_path, var_name, long_len);  % [features x samples]
    [~, N] = size(Y_new);

    fprintf('  M%d training size: %dx%d (features x samples)\n', ...
            s, size(Y_new,1), size(Y_new,2));

    D = D_prev;
    omega_s = zeros(n_atoms, 1);

    for it = 1:iter_gildl
        % 1) OMP coding
        X = zeros(n_atoms, N);
        for j = 1:N
            if exist('omp', 'file') == 2
                X(:, j) = omp(D, Y_new(:, j), sparsity);
            else
                % simple least-squares + sparsification fallback
                x_ls = pinv(D) * Y_new(:, j);
                [~, idx] = sort(abs(x_ls), 'descend');
                x_sparse = zeros(size(x_ls));
                k_use = min(sparsity, numel(idx));
                x_sparse(idx(1:k_use)) = x_ls(idx(1:k_use));
                X(:, j) = x_sparse;
            end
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
        L_after  = norm(Y_new - D      * X, 'fro')^2;
        deltaL   = max(L_before - L_after, 0);
        omega_s  = omega_s + deltaL;

        fprintf('    Iter %2d: L_before=%.4e, L_after=%.4e, deltaL=%.4e\n', ...
                it, L_before, L_after, deltaL);
    end

    % 4) Update weights Ws
    w_tilde = omega_s ./ (vecnorm(D - D_prev).^2 + zeta);
    Ws = Ws + lambdaProtect * diag(w_tilde);

    Dictionary_history{s} = D;
    D_prev = D;

    fprintf('  Mode %d finished. max diag(Ws) = %.2e\n', s, max(diag(Ws)));
end

%% Save final dictionary and history
fprintf('\nSaving GILDL-TE dictionaries...\n');

Dlast_TE_GILDL = D_prev;
save('Dlast_TE_GILDL.mat', 'Dlast_TE_GILDL');

gildl_te_results = struct();
gildl_te_results.method             = 'GILDL_TE';
gildl_te_results.Dictionary_history = Dictionary_history;
gildl_te_results.Ws                 = Ws;
gildl_te_results.parameters = struct( ...
    'all_modes',     all_modes, ...
    'n_atoms',       n_atoms, ...
    'sparsity',      sparsity, ...
    'iter_KSVD',     iter_KSVD, ...
    'iter_gildl',    iter_gildl, ...
    'lambdaProtect', lambdaProtect, ...
    'eps_norm',      eps_norm, ...
    'zeta',          zeta, ...
    'long_len',      long_len);

save('gildl_te_results.mat', 'gildl_te_results');

fprintf('  Final dictionary saved to : Dlast_TE_GILDL.mat\n');
fprintf('  Full results saved to     : gildl_te_results.mat\n');

%% Analysis: NMSE and PSD calculation
fprintf('\n========== Analysis ==========\n');

NMSE_history = zeros(all_modes - 1, 1);
PSD_history = zeros(all_modes - 1, 1);
epsilon = 1e-8;
energy_thresh = 0.90;  % Energy threshold for principal subspace

for i = 2:all_modes
    D_prev = Dictionary_history{i - 1};
    D_curr = Dictionary_history{i};

    % NMSE: Normalized Mean Square Error (atom drift)
    deltaD = D_curr - D_prev;
    NMSE_history(i - 1) = mean(mean((deltaD.^2) ./ (D_prev.^2 + epsilon)));

    % PSD: Principal Subspace Deviation
    % SVD of previous dictionary
    [U_prev, S_prev, ~] = svd(D_prev, 'econ');
    sing_prev = diag(S_prev);
    energy_prev = cumsum(sing_prev.^2) / sum(sing_prev.^2);
    k_prev = find(energy_prev >= energy_thresh, 1, 'first');
    if isempty(k_prev), k_prev = size(U_prev, 2); end

    % SVD of current dictionary
    [U_curr, S_curr, ~] = svd(D_curr, 'econ');
    sing_curr = diag(S_curr);
    energy_curr = cumsum(sing_curr.^2) / sum(sing_curr.^2);
    k_curr = find(energy_curr >= energy_thresh, 1, 'first');
    if isempty(k_curr), k_curr = size(U_curr, 2); end

    % Use minimum dimension for comparison
    k_use = min(k_prev, k_curr);
    U_prev_use = U_prev(:, 1:k_use);
    U_curr_use = U_curr(:, 1:k_use);

    % PSD = arccos(sigma_min(U_prev' * U_curr))
    sv_min = min(svd(U_prev_use' * U_curr_use));
    sv_min = min(max(sv_min, -1), 1);  % Clamp to [-1, 1]
    PSD_history(i - 1) = acos(sv_min) * 180 / pi;  % Convert to degrees

    fprintf('  M%d -> M%d: NMSE = %.6f, PSD = %.4f deg\n', i - 1, i, NMSE_history(i - 1), PSD_history(i - 1));
end

% Save NMSE and PSD to results
gildl_te_results.NMSE_history = NMSE_history;
gildl_te_results.PSD_history = PSD_history;
gildl_te_results.avg_NMSE = mean(NMSE_history);
gildl_te_results.avg_PSD = mean(PSD_history);
save('gildl_te_results.mat', 'gildl_te_results');

% Save NMSE/PSD to CSV
nmse_psd_table = table((2:all_modes)', NMSE_history, PSD_history, ...
    'VariableNames', {'Target_Mode', 'NMSE', 'PSD_deg'});
writetable(nmse_psd_table, 'NMSE_PSD_GILDL_TE.csv');
fprintf('  NMSE/PSD table saved to: NMSE_PSD_GILDL_TE.csv\n');

fprintf('\nGILDL learning on TE dataset finished.\n');
fprintf('Average NMSE: %.6f\n', mean(NMSE_history));
fprintf('Average PSD: %.4f deg\n', mean(PSD_history));

%% Local helper: TE data loading & preprocessing
function Y = load_tep_data(mat_path, var_name, long_len)
    % Load specified variable from TE .mat file and:
    % 1) delete columns 46, 50, 53:end (matching Python 45,49,52:end),
    % 2) truncate to first long_len time points,
    % 3) standardize each variable (zero mean, unit std),
    % 4) output as [features x samples].

    S = load(mat_path, var_name);
    X = S.(var_name);  % [time x variables]

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    % Column deletion
    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    % Time truncation
    X = X(1:long_len, :);

    % Standardization
    mu = mean(X, 1);
    sigma = std(X, 0, 1);
    sigma(sigma < 1e-8) = 1e-8;
    X = (X - mu) ./ sigma;

    % [features x samples]
    Y = X.';
end

%% Fallback dictionary learning when ksvd_simple is not available
function Dict = simple_dict_learning(Y, D_init, sparsity, n_iter)
    Dict = D_init;
    [~, n_atoms] = size(Dict);
    N = size(Y, 2);

    for iter = 1:n_iter
        % Sparse coding
        X = zeros(n_atoms, N);
        for i = 1:N
            residual = Y(:, i);
            for s = 1:sparsity
                [~, best_atom] = max(abs(Dict' * residual));
                X(best_atom, i) = Dict(:, best_atom)' * residual;
                residual = residual - X(best_atom, i) * Dict(:, best_atom);
            end
        end

        % Dictionary update by rank-1 SVD
        for k = 1:n_atoms
            used = find(X(k, :) ~= 0);
            if isempty(used)
                continue;
            end
            E = Y(:, used) - Dict * X(:, used) + Dict(:, k) * X(k, used);
            [U, S, V] = svd(E, 'econ');
            Dict(:, k) = U(:, 1);
            X(k, used) = S(1, 1) * V(:, 1)';
        end

        % Column normalization
        Dict = Dict ./ vecnorm(Dict);
    end
end

