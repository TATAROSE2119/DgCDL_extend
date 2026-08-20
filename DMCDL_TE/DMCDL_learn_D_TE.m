%% DMCDL for TE dataset (M1–M3)
% Apply DMCDL to TE_data M1, M2, M3 (d00) with
% column selection + standardization (per variable) and
% incremental learning across modes.

clc; clear; close all;
rng(42);

fprintf('========== DMCDL on TE dataset (M1–M3) ==========\n');
fprintf('Dataset: TE_data (M1~M3, d00, delete vars 45,49,52+, first 3000 samples)\n');
fprintf('Method : DMCDL (Dual-Memory Continual Dictionary Learning)\n\n');

%% Hyper-parameters
n_atoms   = 60;
sparsity  = 4;
n_iter    = 100;
lambda_x  = 1e-1;
lambda_1  = 1e-6;
zeta      = 1e-12;
M         = 100;
all_modes = 3;

fprintf('Parameters:\n');
fprintf('  n_atoms  : %d\n', n_atoms);
fprintf('  sparsity : %d\n', sparsity);
fprintf('  n_iter   : %d\n', n_iter);
fprintf('  memory M : %d\n', M);

Dictionary_history = cell(all_modes, 1);
Weight_history     = cell(all_modes, 1);
Memory_history     = cell(all_modes, 1);
Threshold_history  = zeros(all_modes, 1);
Yh_all             = [];

long_len = 1000;

%% Locate TE_data root robustly (search upwards)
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
    error('DMCDL_learn_D_TE:TEDataNotFound', ...
          'Cannot find TE_data directory. Please check project path.');
end

%% Mode 1: initial learning (M1)
fprintf('\n=== Mode 1: initial learning (M1) ===\n');

mat_path_M1 = fullfile(te_root, 'M1', 'm1d00.mat');
Y1 = load_tep_data(mat_path_M1, 'm1d00', long_len);   % [features x samples]
[m, n1] = size(Y1);

fprintf('  M1 training size: %dx%d (features x samples)\n', m, n1);

[D, X, ~, W] = dmcdl_initial(Y1, n_atoms, sparsity, n_iter, lambda_1, zeta);
Rtr          = compute_threshold(D, X, Y1);
Yh           = select_memory_samples(Y1, D, X, Rtr, M);
Yh_all       = Yh;

Dictionary_history{1} = D;
Weight_history{1}     = W;
Memory_history{1}     = Yh;
Threshold_history(1)  = Rtr;

fprintf('  Mode 1 done: dict=%dx%d, Rtr=%.6f, memory=%d\n', ...
        size(D, 1), size(D, 2), Rtr, size(Yh, 2));

%% Mode 2: incremental learning (M2)
fprintf('\n=== Mode 2: incremental learning (M2) ===\n');

mat_path_M2 = fullfile(te_root, 'M2', 'm2d00.mat');
Y2 = load_tep_data(mat_path_M2, 'm2d00', long_len);
[~, n2] = size(Y2);

fprintf('  M2 training size: %dx%d (features x samples)\n', size(Y2, 1), n2);

Y_concat = [Y2, Yh_all];
fprintf('  Concatenated size: %dx%d (new %d + memory %d)\n', ...
        size(Y_concat, 1), size(Y_concat, 2), n2, size(Yh_all, 2));

[D, X] = dmcdl_incremental(D, W, Y_concat, ...
                           n_atoms, sparsity, n_iter, lambda_x);
Rtr = compute_threshold(D, X, Y_concat);
X_current = X(:, 1:n2);
Yh = select_memory_samples(Y2, D, X_current, Rtr, M);
Yh_all = [Yh_all, Yh];
W = compute_importance_weights(X, lambda_1);

Dictionary_history{2} = D;
Weight_history{2}     = W;
Memory_history{2}     = Yh;
Threshold_history(2)  = Rtr;

fprintf('  Mode 2 done: dict=%dx%d, Rtr=%.6f, memory=%d\n', ...
        size(D, 1), size(D, 2), Rtr, size(Yh, 2));

%% Mode 3: incremental learning (M3)
fprintf('\n=== Mode 3: incremental learning (M3) ===\n');

mat_path_M3 = fullfile(te_root, 'M3', 'm3d00.mat');
Y3 = load_tep_data(mat_path_M3, 'm3d00', long_len);
[~, n3] = size(Y3);

fprintf('  M3 training size: %dx%d (features x samples)\n', size(Y3, 1), n3);

Y_concat = [Y3, Yh_all];
fprintf('  Concatenated size: %dx%d (new %d + memory %d)\n', ...
        size(Y_concat, 1), size(Y_concat, 2), n3, size(Yh_all, 2));

[D, X] = dmcdl_incremental(D, W, Y_concat, ...
                           n_atoms, sparsity, n_iter, lambda_x);
Rtr = compute_threshold(D, X, Y_concat);
X_current = X(:, 1:n3);
Yh = select_memory_samples(Y3, D, X_current, Rtr, M);
Yh_all = [Yh_all, Yh];
W = compute_importance_weights(X, lambda_1);

Dictionary_history{3} = D;
Weight_history{3}     = W;
Memory_history{3}     = Yh;
Threshold_history(3)  = Rtr;

fprintf('  Mode 3 done: dict=%dx%d, Rtr=%.6f, memory=%d\n', ...
        size(D, 1), size(D, 2), Rtr, size(Yh, 2));

%% Save final model and history
fprintf('\nSaving results...\n');

D_final_te = D;
save('D_final_TE_dmcdl.mat', 'D_final_te');

dmcdl_te_results = struct();
dmcdl_te_results.method             = 'DMCDL_TE';
dmcdl_te_results.Dictionary_history = Dictionary_history;
dmcdl_te_results.Weight_history     = Weight_history;
dmcdl_te_results.Memory_history     = Memory_history;
dmcdl_te_results.Threshold_history  = Threshold_history;
dmcdl_te_results.parameters = struct( ...
    'n_atoms',   n_atoms, ...
    'sparsity',  sparsity, ...
    'n_iter',    n_iter, ...
    'lambda_x',  lambda_x, ...
    'lambda_1',  lambda_1, ...
    'M',         M, ...
    'long_len',  long_len);

save('dmcdl_te_results.mat', 'dmcdl_te_results');

fprintf('  Final dictionary saved to : D_final_TE_dmcdl.mat\n');
fprintf('  Full results saved to     : dmcdl_te_results.mat\n');

%% Analysis and visualization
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

    fprintf('  M%d -> M%d: NMSE = %3f, PSD = %.2f deg\n', i - 1, i, NMSE_history(i - 1), PSD_history(i - 1));
end

% Save NMSE and PSD to results
dmcdl_te_results.NMSE_history = NMSE_history;
dmcdl_te_results.PSD_history = PSD_history;
dmcdl_te_results.avg_NMSE = mean(NMSE_history);
dmcdl_te_results.avg_PSD = mean(PSD_history);

% Save NMSE/PSD to CSV
nmse_psd_table = table((2:all_modes)', NMSE_history, PSD_history, ...
    'VariableNames', {'Target_Mode', 'NMSE', 'PSD_deg'});
writetable(nmse_psd_table, 'NMSE_PSD_DMCDL_TE.csv');
fprintf('  NMSE/PSD table saved to: NMSE_PSD_DMCDL_TE.csv\n');

fprintf('\nWeight matrix evolution:\n');
for i = 1:all_modes
    W_i = Weight_history{i};
    weight_norm  = norm(W_i, 'fro');
    weight_trace = trace(W_i);
    fprintf('  Mode %d: ||W||_F=%.4f, trace=%.4f\n', i, weight_norm, weight_trace);
end

fprintf('\nMemory pool evolution:\n');
for i = 1:all_modes
    Yh_i = Memory_history{i};
    memory_size = size(Yh_i, 2);
    fprintf('  Mode %d: memory size=%d, Rtr=%.6f\n', ...
            i, memory_size, Threshold_history(i));
end

fprintf('\nGenerating figures...\n');

figure('Position', [100, 100, 1200, 800]);

subplot(2, 3, 1);
imagesc(Dictionary_history{1});
colorbar;
title('Mode 1 dictionary (M1)', 'FontSize', 12);
xlabel('Atom index');
ylabel('Feature dim');

subplot(2, 3, 2);
imagesc(Dictionary_history{2});
colorbar;
title('Mode 2 dictionary (M2)', 'FontSize', 12);
xlabel('Atom index');
ylabel('Feature dim');

subplot(2, 3, 3);
imagesc(Dictionary_history{3});
colorbar;
title('Mode 3 dictionary (M3)', 'FontSize', 12);
xlabel('Atom index');
ylabel('Feature dim');

subplot(2, 3, 4);
plot(2:all_modes, NMSE_history, 'bo-', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('Target mode');
ylabel('NMSE');
title('DMCDL-TE: NMSE evolution', 'FontSize', 12);
grid on;
for i = 1:length(NMSE_history)
    text(i + 1, NMSE_history(i), sprintf('%.4f', NMSE_history(i)), ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
end

subplot(2, 3, 5);
plot(2:all_modes, PSD_history, 'mo-', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('Target mode');
ylabel('PSD (degrees)');
title('DMCDL-TE: PSD evolution', 'FontSize', 12);
grid on;
for i = 1:length(PSD_history)
    text(i + 1, PSD_history(i), sprintf('%.2f', PSD_history(i)), ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
end

subplot(2, 3, 6);
plot(1:all_modes, Threshold_history, 'go-', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('Mode');
ylabel('Reconstruction threshold Rtr');
title('Threshold evolution', 'FontSize', 12);
grid on;

sgtitle('DMCDL on TE dataset (M1–M3)', 'FontSize', 16);

savefig('dmcdl_te_analysis.fig');
fprintf('  Figure saved to: dmcdl_te_analysis.fig\n');

fprintf('\nDMCDL learning on TE dataset finished.\n');
fprintf('Average NMSE: %f\n', mean(NMSE_history));
fprintf('Average PSD: %.2f deg\n', mean(PSD_history));
fprintf('Final ||W||_F: %.4f\n', norm(Weight_history{end}, 'fro'));
fprintf('Final memory size (per mode): %d\n', size(Memory_history{end}, 2));
fprintf('Total memory size: %d\n', size(Yh_all, 2));

%% Local function: TE data loading and preprocessing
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

function Rtr = compute_threshold(D, X, Y)
    R_full = vecnorm(Y - D * X).^2;
    R_valid = R_full(isfinite(R_full));
    if isempty(R_valid)
        Rtr = 0;
        return;
    end
    try
        pd = fitdist(R_valid', 'Kernel', 'Bandwidth', []);
        Rtr = icdf(pd, 0.99);
    catch
        Rtr = quantile(R_valid, 0.99);
    end
end

function Yh = select_memory_samples(Y, D, X, Rtr, M)
    mu = mean(Y, 2);
    rho = vecnorm(Y - mu).^2;
    t = ceil(M / 2);
    [~, idxR] = mink(rho, t);

    R = vecnorm(Y - D * X).^2;
    if any(~isfinite(R))
        R_valid = R(isfinite(R));
        if isempty(R_valid)
            R(:) = 0;
        else
            fill_val = max(R_valid);
            R(~isfinite(R)) = fill_val;
        end
    end
    dis = abs(R - Rtr);
    [~, idxD] = mink(dis, M - numel(idxR));

    Yh = Y(:, unique([idxR idxD]));
end

function W = compute_importance_weights(X, lambda_w)
    w = sum(X.^2, 2);
    max_w = max(w);
    if max_w > 0
        w = w / max_w;
    end
    W = lambda_w * diag(w);
end
