% EaLDL dictionary learning on number_data dataset (5 modes)
% Implements Algorithm 1 (initial modeling) and Algorithm 2 (lifelong
% element-wise update) on number_data modes 1-5.
%
% Data: mode*_train.mat for training
% Output: Dictionary, NMSE, PSD

clear; clc; close all;
rng(42);

fprintf('========== EaLDL on number_data (5 modes) ==========\n');

%% Hyper-parameters
params.K       = 10;     % number of dictionary atoms
params.T       = 3;      % sparsity level for OMP
params.xi      = 100;   % damping factor in importance denominator
params.lambda2 = 0.01;      % constraint weight for surrogate loss
params.iter    = 50;     % iterations per mode
params.lambda1 = 0.1;    % L1 regularization (not explicitly used here)

all_modes = 5;           % 5 modes in number_data

fprintf('Parameters:\n');
fprintf('  K       = %d (atoms)\n', params.K);
fprintf('  T       = %d (sparsity)\n', params.T);
fprintf('  xi      = %.3g\n', params.xi);
fprintf('  lambda2 = %.3g\n', params.lambda2);
fprintf('  iter    = %d\n', params.iter);

Dictionary_history = cell(all_modes, 1);
Omega_history      = cell(all_modes, 1);
Trajectory_history = cell(all_modes, 1);

%% Locate number_data root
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
    error('EaLDL_learn_D_number:DataNotFound', 'number_data directory not found.');
end
fprintf('Data root: %s\n\n', data_root);

%% Mode 1: initial learning (Algorithm 1)
fprintf('=== Mode 1: initial learning ===\n');

mat_path = fullfile(data_root, 'mode1_train.mat');
Y1 = load_number_data(mat_path);
[m, n1] = size(Y1);

fprintf('  Mode 1 training size: %dx%d (features x samples)\n', m, n1);

[D1, Omega1, D_traj1] = train_initial_mode(Y1, params);

Dictionary_history{1} = D1;
Omega_history{1}      = Omega1;
Trajectory_history{1} = D_traj1;

fprintf('  Mode 1 done: dict=%dx%d\n', size(D1, 1), size(D1, 2));

D_prev       = D1;
Omega_global = Omega1;
D_traj_prev  = D_traj1;

%% Modes 2-5: lifelong update (Algorithm 2)
for mode = 2:all_modes
    fprintf('\n=== Mode %d: lifelong update ===\n', mode);

    mat_path = fullfile(data_root, sprintf('mode%d_train.mat', mode));
    Y_new = load_number_data(mat_path);
    [~, n_new] = size(Y_new);

    fprintf('  Mode %d training size: %dx%d (features x samples)\n', mode, size(Y_new, 1), n_new);

    [D_new, Omega_new, D_traj_new] = train_continuous_update(Y_new, D_prev, Omega_global, params);

    Dictionary_history{mode} = D_new;
    Omega_history{mode}      = Omega_new;
    Trajectory_history{mode} = D_traj_new;

    % Update global importance
    Omega_global = update_global_importance(Omega_global, Omega_new, D_traj_prev, D_traj_new, params);
    D_prev = D_new;
    D_traj_prev = D_traj_new;

    fprintf('  Mode %d done: dict=%dx%d\n', mode, size(D_new, 1), size(D_new, 2));
end

%% Save results
fprintf('\nSaving EaLDL-number dictionaries...\n');

D_final = D_prev;
save(fullfile(this_dir, 'D_final_number_ealdl.mat'), 'D_final');

ealdl_number_results = struct();
ealdl_number_results.method             = 'EaLDL_number';
ealdl_number_results.Dictionary_history = Dictionary_history;
ealdl_number_results.Omega_history      = Omega_history;
ealdl_number_results.Omega_global       = Omega_global;
ealdl_number_results.Trajectory_history = Trajectory_history;
ealdl_number_results.parameters         = params;
ealdl_number_results.all_modes          = all_modes;

save(fullfile(this_dir, 'ealdl_number_results.mat'), 'ealdl_number_results');

fprintf('  Final dictionary saved to : D_final_number_ealdl.mat\n');
fprintf('  Full results saved to     : ealdl_number_results.mat\n');

%% Analysis: NMSE and PSD calculation
fprintf('\n========== Analysis: NMSE and PSD ==========\n');

NMSE_history = zeros(all_modes - 1, 1);
PSD_history = zeros(all_modes - 1, 1);
epsilon = 1e-8;
energy_thresh = 0.90;

for i = 2:all_modes
    D_prev_i = Dictionary_history{i - 1};
    D_curr_i = Dictionary_history{i};

    % NMSE: Normalized Mean Square Error (atom drift)
    deltaD = D_curr_i - D_prev_i;
    NMSE_history(i - 1) = mean(mean((deltaD.^2) ./ (D_prev_i.^2 + epsilon)));

    % PSD: Principal Subspace Deviation
    [U_prev, S_prev, ~] = svd(D_prev_i, 'econ');
    sing_prev = diag(S_prev);
    energy_prev = cumsum(sing_prev.^2) / sum(sing_prev.^2);
    k_prev = find(energy_prev >= energy_thresh, 1, 'first');
    if isempty(k_prev), k_prev = size(U_prev, 2); end

    [U_curr, S_curr, ~] = svd(D_curr_i, 'econ');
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

% Save NMSE and PSD
ealdl_number_results.NMSE_history = NMSE_history;
ealdl_number_results.PSD_history = PSD_history;
ealdl_number_results.avg_NMSE = mean(NMSE_history);
ealdl_number_results.avg_PSD = mean(PSD_history);
save(fullfile(this_dir, 'ealdl_number_results.mat'), 'ealdl_number_results');

% Save to CSV
nmse_psd_table = table((2:all_modes)', NMSE_history, PSD_history, ...
    'VariableNames', {'Target_Mode', 'NMSE', 'PSD_deg'});
writetable(nmse_psd_table, fullfile(this_dir, 'NMSE_PSD_EaLDL_number.csv'));
fprintf('  NMSE/PSD table saved to: NMSE_PSD_EaLDL_number.csv\n');

fprintf('\n========== Summary ==========\n');
fprintf('Average NMSE: %.6f\n', mean(NMSE_history));
fprintf('Average PSD: %.4f deg\n', mean(PSD_history));
fprintf('\nEaLDL learning on number_data finished.\n');

%% Local helper: data loading
function Y = load_number_data(mat_path)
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
    mu = mean(X, 2);
    sigma = std(X, 0, 2);
    sigma(sigma < 1e-8) = 1e-8;
    Y = (X - mu) ./ sigma;
end
