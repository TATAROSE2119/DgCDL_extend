% EaLDL dictionary learning on TE dataset (M1–M3, d00)
% Implements Algorithm 1 (initial modeling) and Algorithm 2 (lifelong
% element-wise update) on Tennessee Eastman (TE) modes M1–M3.
%
% Data preprocessing follows DMCDL_LEARN_D_TE:
%   - delete columns 46, 50, 53:end
%   - keep first long_len samples
%   - standardize each variable (zero mean, unit std)
%   - output as [features x samples]

clear; clc; close all;
rng(42);

fprintf('========== EaLDL on TE dataset (M1–M3, d00) ==========\n');

%% Hyper-parameters (following EaLDL paper-style notation)
params.K       = 80;     % number of dictionary atoms
params.T       = 4;      % sparsity level for OMP
params.xi      = 0.01;   % damping factor in importance denominator
params.lambda2 = 1;      % constraint weight for surrogate loss
params.iter    = 50;     % iterations per mode
params.lambda1 = 0.1;    % L1 regularization (not explicitly used here)

long_len = 3000;         % TE sequence length used for training
all_modes = 3;           % M1, M2, M3

fprintf('Parameters:\n');
fprintf('  K       = %d (atoms)\n', params.K);
fprintf('  T       = %d (sparsity)\n', params.T);
fprintf('  xi      = %.3g\n', params.xi);
fprintf('  lambda2 = %.3g\n', params.lambda2);
fprintf('  iter    = %d\n', params.iter);
fprintf('  long_len= %d\n', long_len);

Dictionary_history = cell(all_modes, 1);
Omega_history      = cell(all_modes, 1);
Trajectory_history = cell(all_modes, 1);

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
    error('EaLDL_learn_D_TE:TEDataNotFound', ...
          'Cannot find TE_data directory (searched up to 4 levels).');
end
fprintf('TE_data root: %s\n', te_root);

%% Mode 1: initial learning on M1 d00 (Algorithm 1)
fprintf('\n=== Mode 1: initial learning (M1 d00) ===\n');

mat_M1_00 = fullfile(te_root, 'M1', 'm1d00.mat');
Y1 = load_tep_data(mat_M1_00, 'm1d00', long_len);  % [features x samples]
[m, n1] = size(Y1);

fprintf('  M1 training size: %dx%d (features x samples)\n', m, n1);

[D1, Omega1, D_traj1] = train_initial_mode(Y1, params);

Dictionary_history{1} = D1;
Omega_history{1}      = Omega1;
Trajectory_history{1} = D_traj1;

fprintf('  Mode 1 done: dict=%dx%d\n', size(D1, 1), size(D1, 2));

% Save for subsequent modes
D_prev       = D1;
Omega_global = Omega1;      % Omega^{1,*}

%% Mode 2: lifelong update on M2 d00 (Algorithm 2)
fprintf('\n=== Mode 2: lifelong update (M2 d00) ===\n');

mat_M2_00 = fullfile(te_root, 'M2', 'm2d00.mat');
Y2 = load_tep_data(mat_M2_00, 'm2d00', long_len);
[~, n2] = size(Y2);

fprintf('  M2 training size: %dx%d (features x samples)\n', size(Y2, 1), n2);

Omega_current_task = Omega_global;  % Omega^{1,*} as constraint for Mode 2

[D2, Omega2, D_traj2] = train_continuous_update(Y2, D_prev, Omega_current_task, params);

Dictionary_history{2} = D2;
Omega_history{2}      = Omega2;
Trajectory_history{2} = D_traj2;

% Update global importance Omega^{2,*} using Eq.(26)-style recursion
Omega_global = update_global_importance(Omega_global, Omega2, D_traj1, D_traj2, params);
D_prev = D2;

fprintf('  Mode 2 done: dict=%dx%d\n', size(D2, 1), size(D2, 2));

%% Mode 3: lifelong update on M3 d00 (Algorithm 2)
fprintf('\n=== Mode 3: lifelong update (M3 d00) ===\n');

mat_M3_00 = fullfile(te_root, 'M3', 'm3d00.mat');
Y3 = load_tep_data(mat_M3_00, 'm3d00', long_len);
[~, n3] = size(Y3);

fprintf('  M3 training size: %dx%d (features x samples)\n', size(Y3, 1), n3);

% Use Omega_global (fused from Modes 1–2) as constraint for Mode 3
[D3, Omega3, D_traj3] = train_continuous_update(Y3, D_prev, Omega_global, params);

Dictionary_history{3} = D3;
Omega_history{3}      = Omega3;
Trajectory_history{3} = D_traj3;

fprintf('  Mode 3 done: dict=%dx%d\n', size(D3, 1), size(D3, 2));

%% Save final dictionary and learning history
fprintf('\nSaving EaLDL-TE dictionaries and importance matrices...\n');

D_final_te = D3;
save('D_final_TE_ealdl.mat', 'D_final_te');

ealdl_te_results = struct();
ealdl_te_results.method             = 'EaLDL_TE';
ealdl_te_results.Dictionary_history = Dictionary_history;
ealdl_te_results.Omega_history      = Omega_history;
ealdl_te_results.Omega_global       = Omega_global;
ealdl_te_results.Trajectory_history = Trajectory_history;
ealdl_te_results.parameters = struct( ...
    'K',       params.K, ...
    'T',       params.T, ...
    'xi',      params.xi, ...
    'lambda2', params.lambda2, ...
    'iter',    params.iter, ...
    'long_len', long_len);

save('ealdl_te_results.mat', 'ealdl_te_results');

fprintf('  Final dictionary saved to : D_final_TE_ealdl.mat\n');
fprintf('  Full results saved to     : ealdl_te_results.mat\n');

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
ealdl_te_results.NMSE_history = NMSE_history;
ealdl_te_results.PSD_history = PSD_history;
ealdl_te_results.avg_NMSE = mean(NMSE_history);
ealdl_te_results.avg_PSD = mean(PSD_history);
save('ealdl_te_results.mat', 'ealdl_te_results');

% Save NMSE/PSD to CSV
nmse_psd_table = table((2:all_modes)', NMSE_history, PSD_history, ...
    'VariableNames', {'Target_Mode', 'NMSE', 'PSD_deg'});
writetable(nmse_psd_table, 'NMSE_PSD_EaLDL_TE.csv');
fprintf('  NMSE/PSD table saved to: NMSE_PSD_EaLDL_TE.csv\n');

fprintf('\nEaLDL learning on TE dataset finished.\n');
fprintf('Average NMSE: %.6f\n', mean(NMSE_history));
fprintf('Average PSD: %.4f deg\n', mean(PSD_history));

%% Local helper: TE data loading and preprocessing
function Y = load_tep_data(mat_path, var_name, long_len)
    % Load TE .mat file and apply:
    % - variable selection (delete columns 46, 50, 53:end)
    % - truncate to first long_len samples
    % - standardize each variable (zero mean, unit std)
    % - output as [features x samples]

    data_struct = load(mat_path, var_name);
    X = data_struct.(var_name);  % [time x variables]

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    % Column deletion matching Python:
    % Python (0-based): delete 45, 49 and 52: end
    % MATLAB (1-based): delete 46, 50 and 53: end
    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    % Truncate in time
    X = X(1:long_len, :);

    % Standardize each variable (column)
    mu = mean(X, 1);
    sigma = std(X, 0, 1);
    sigma(sigma < 1e-8) = 1e-8;
    X = (X - mu) ./ sigma;

    % Transpose to [features x samples]
    Y = X.';
end

