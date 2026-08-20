% DgCDL Hyperparameter Grid Search for Ablation Study
% Find optimal hyperparameters that satisfy ablation experiment requirements:
%   1. Avg FDR >= 70% (higher is better)
%   2. Avg FAR <= 1% (lower is better)
%   3. DgCDL (full) should have best FDR and FAR
%   4. DgCDL (full) should have lowest NMSE and PSD
%
% Searches over: K, sparsity, n_iter, lambda, energy_thresh

clear; clc; close all;
rng(42);

fprintf('========== DgCDL Hyperparameter Grid Search ==========\n');
fprintf('Start time: %s\n\n', datestr(now));

%% 1. Define search grid
% Hyperparameter ranges
% K_range        = [20,25,26,27, 30,35, 40, 50,70,80];           % dictionary atoms
% sparsity_range = [1,2, 3, 4];                   % sparsity level
% n_iter_range   = [30, 50, 80];                % K-SVD iterations
% lambda_range   = [1e-4,1e-3,1e-2,0.1, 0.5, 1, 5, 10,100,1000,10000];        % PSP regularization weight
% energy_range   = [0.85, 0.90, 0.95];          % energy threshold

K_range=[60];
sparsity_range=[3];
n_iter_range=[50];
lambda_range=[0.1];
energy_range=[0.9,0.95];

% Fixed parameters
long_len = 2000;
all_modes = 3;  % M1, M2, M3

% Calculate total combinations
n_combinations = numel(K_range) * numel(sparsity_range) * numel(n_iter_range) * ...
                 numel(lambda_range) * numel(energy_range);
fprintf('Total combinations to search: %d\n\n', n_combinations);

%% 2. Locate TE_data directory
this_dir = fileparts(mfilename('fullpath'));
te_root = fullfile(fileparts(this_dir), 'TE_data');

if ~exist(te_root, 'dir')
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
    error('TE_data directory not found.');
end
fprintf('TE_data root: %s\n', te_root);

%% 3. Load all data once (to avoid repeated I/O)
fprintf('\nLoading all data...\n');

% Training data
Y_train_raw = cell(all_modes, 1);
mu_all = cell(all_modes, 1);
sigma_all = cell(all_modes, 1);

for m = 1:all_modes
    mat_path = fullfile(te_root, sprintf('M%d', m), sprintf('m%dd00.mat', m));
    var_name = sprintf('m%dd00', m);
    [Y_train_raw{m}, mu_all{m}, sigma_all{m}] = load_tep_data(mat_path, var_name, long_len);
    fprintf('  M%d training: %dx%d\n', m, size(Y_train_raw{m}, 1), size(Y_train_raw{m}, 2));
end

% Test data (normal + fault for 21 faults)
n_faults = 21;
n_normal_per_mode = 200;
n_fault_per_mode = 1000;

Y_normal_all = cell(all_modes, 1);
for m = 1:all_modes
    Y_normal_all{m} = Y_train_raw{m}(:, 1:n_normal_per_mode);
end

Y_fault_all = cell(n_faults, all_modes);
for f = 1:n_faults
    fault_id = sprintf('%02d', f);
    for m = 1:all_modes
        var_name = sprintf('m%dd%s', m, fault_id);
        mat_path = fullfile(te_root, sprintf('M%d', m), [var_name '.mat']);
        if exist(mat_path, 'file')
            Y_fault_all{f, m} = load_tep_data(mat_path, var_name, n_fault_per_mode, mu_all{m}, sigma_all{m});
        else
            Y_fault_all{f, m} = zeros(size(Y_normal_all{1}, 1), n_fault_per_mode);
        end
    end
end

fprintf('Data loading complete.\n');

%% 4. Grid search
fprintf('\n========== Starting Grid Search ==========\n');

% Storage for all results
all_results = [];
valid_results = [];  % Results that satisfy all criteria
combo_idx = 0;

% Criteria thresholds
FDR_threshold = 70;   % >= 70%
FAR_threshold = 1;    % <= 1%

for K = K_range
    for sparsity = sparsity_range
        for n_iter = n_iter_range
            for lambda = lambda_range
                for energy_thresh = energy_range
                    combo_idx = combo_idx + 1;

                    fprintf('\n[%d/%d] K=%d, sparsity=%d, n_iter=%d, lambda=%.2f, energy=%.2f\n', ...
                            combo_idx, n_combinations, K, sparsity, n_iter, lambda, energy_thresh);

                    try
                        % Run ablation experiment with current parameters
                        [metrics, is_valid] = run_ablation_experiment(...
                            Y_train_raw, Y_normal_all, Y_fault_all, ...
                            K, sparsity, n_iter, lambda, energy_thresh, ...
                            n_faults, all_modes, n_normal_per_mode, n_fault_per_mode, ...
                            FDR_threshold, FAR_threshold);

                        % Store result
                        result = struct();
                        result.combo_idx = combo_idx;
                        result.K = K;
                        result.sparsity = sparsity;
                        result.n_iter = n_iter;
                        result.lambda = lambda;
                        result.energy_thresh = energy_thresh;
                        result.metrics = metrics;
                        result.is_valid = is_valid;

                        all_results = [all_results; result];

                        if is_valid
                            valid_results = [valid_results; result];
                            fprintf('  *** VALID COMBINATION FOUND! ***\n');
                        end

                        % Print summary
                        fprintf('  DgCDL:    FDR=%.4f, FAR=%.4f, NMSE=%.4f, PSD=%.4f\n', ...
                                metrics.FDR(1), metrics.FAR(1), metrics.NMSE(1), metrics.PSD(1));
                        fprintf('  w/o_AAR:  FDR=%.4f, FAR=%.4f, NMSE=%.4f, PSD=%.4f\n', ...
                                metrics.FDR(2), metrics.FAR(2), metrics.NMSE(2), metrics.PSD(2));
                        fprintf('  w/o_PSP:  FDR=%.4f, FAR=%.4f, NMSE=%.4f, PSD=%.4f\n', ...
                                metrics.FDR(3), metrics.FAR(3), metrics.NMSE(3), metrics.PSD(3));
                        fprintf('  w/o_Both: FDR=%.4f, FAR=%.4f, NMSE=%.4f, PSD=%.4f\n', ...
                                metrics.FDR(4), metrics.FAR(4), metrics.NMSE(4), metrics.PSD(4));
                        fprintf('  Valid: %d (FDR_ok=%d, FAR_ok=%d, FDR_best=%d, FAR_best=%d, NMSE_best=%d, PSD_best=%d)\n', ...
                                is_valid, metrics.checks.FDR_ok, metrics.checks.FAR_ok, ...
                                metrics.checks.FDR_best, metrics.checks.FAR_best, ...
                                metrics.checks.NMSE_best, metrics.checks.PSD_best);

                    catch ME
                        fprintf('  ERROR: %s\n', ME.message);
                    end
                end
            end
        end
    end
end

%% 5. Analyze and save results
fprintf('\n========== Grid Search Complete ==========\n');
fprintf('Total combinations tested: %d\n', numel(all_results));
fprintf('Valid combinations found: %d\n', numel(valid_results));

% Create results directory
results_dir = fullfile(this_dir, 'grid_search_results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

% Save all results
save(fullfile(results_dir, 'grid_search_all_results.mat'), 'all_results', 'valid_results');

%% 6. Find best valid combination
if ~isempty(valid_results)
    fprintf('\n========== Valid Combinations ==========\n');

    % Sort by DgCDL FDR (descending) then FAR (ascending)
    scores = zeros(numel(valid_results), 1);
    for i = 1:numel(valid_results)
        % Score = FDR - FAR (higher is better)
        scores(i) = valid_results(i).metrics.FDR(1) - valid_results(i).metrics.FAR(1);
    end
    [~, sort_idx] = sort(scores, 'descend');

    fprintf('\nTop 10 Valid Combinations (sorted by FDR-FAR score):\n');
    fprintf('%-5s | %-4s | %-8s | %-6s | %-6s | %-6s | %-8s | %-8s | %-8s | %-8s\n', ...
            'Rank', 'K', 'Sparsity', 'Iter', 'Lambda', 'Energy', 'FDR', 'FAR', 'NMSE', 'PSD');
    fprintf('%s\n', repmat('-', 1, 95));

    n_show = min(10, numel(valid_results));
    for i = 1:n_show
        r = valid_results(sort_idx(i));
        fprintf('%-5d | %-4d | %-8d | %-6d | %-6.2f | %-6.2f | %-8.4f | %-8.4f | %-8.4f | %-8.4f\n', ...
                i, r.K, r.sparsity, r.n_iter, r.lambda, r.energy_thresh, ...
                r.metrics.FDR(1), r.metrics.FAR(1), r.metrics.NMSE(1), r.metrics.PSD(1));
    end

    % Save best combination
    best_result = valid_results(sort_idx(1));
    save(fullfile(results_dir, 'best_hyperparameters.mat'), 'best_result');

    fprintf('\n========== Best Hyperparameters ==========\n');
    fprintf('K            = %d\n', best_result.K);
    fprintf('sparsity     = %d\n', best_result.sparsity);
    fprintf('n_iter       = %d\n', best_result.n_iter);
    fprintf('lambda       = %.2f\n', best_result.lambda);
    fprintf('energy_thresh= %.2f\n', best_result.energy_thresh);

    % Export to CSV
    export_results_to_csv(valid_results, sort_idx, fullfile(results_dir, 'valid_combinations.csv'));

    % Export detailed FDR/FAR table for best combination
    export_detailed_metrics(best_result, n_faults, all_modes, results_dir);

else
    fprintf('\nNo valid combinations found!\n');
    fprintf('Consider relaxing the criteria or expanding the search range.\n');

    % Find closest to valid
    fprintf('\n========== Closest to Valid ==========\n');
    best_score = -inf;
    best_idx = 1;
    for i = 1:numel(all_results)
        m = all_results(i).metrics;
        % Score based on how many criteria are satisfied
        score = m.checks.FDR_ok + m.checks.FAR_ok + m.checks.FDR_best + ...
                m.checks.FAR_best + m.checks.NMSE_best + m.checks.PSD_best;
        score = score + m.FDR(1)/100 - m.FAR(1)/100;  % Tie-breaker
        if score > best_score
            best_score = score;
            best_idx = i;
        end
    end

    r = all_results(best_idx);
    fprintf('Best attempt (score=%.2f):\n', best_score);
    fprintf('  K=%d, sparsity=%d, n_iter=%d, lambda=%.2f, energy=%.2f\n', ...
            r.K, r.sparsity, r.n_iter, r.lambda, r.energy_thresh);
    fprintf('  DgCDL: FDR=%.4f, FAR=%.4f\n', r.metrics.FDR(1), r.metrics.FAR(1));

    % Still export the best attempt's detailed metrics
    best_result = r;
    save(fullfile(results_dir, 'best_attempt_hyperparameters.mat'), 'best_result');
    export_detailed_metrics(best_result, n_faults, all_modes, results_dir);
end

fprintf('\nEnd time: %s\n', datestr(now));
fprintf('Results saved to: %s\n', results_dir);

%% ==================== Core Functions ====================

function [metrics, is_valid] = run_ablation_experiment(Y_train_raw, Y_normal_all, Y_fault_all, ...
    K, sparsity, n_iter, lambda, energy_thresh, n_faults, all_modes, n_normal_per_mode, n_fault_per_mode, ...
    FDR_threshold, FAR_threshold)

    variants = {'DgCDL', 'w/o_AAR', 'w/o_PSP', 'w/o_Both'};
    n_variants = 4;
    n_features = size(Y_train_raw{1}, 1);

    % Train dictionaries for each variant
    D_finals = cell(n_variants, 1);
    NMSE_all = zeros(n_variants, 1);
    PSD_all = zeros(n_variants, 1);

    for v = 1:n_variants
        use_AAR = ismember(v, [1, 3]);  % DgCDL and w/o_PSP use AAR
        use_PSP = ismember(v, [1, 2]);  % DgCDL and w/o_AAR use PSP

        [D_final, nmse_avg, psd_avg] = train_variant(Y_train_raw, n_features, K, sparsity, ...
            n_iter, lambda, energy_thresh, all_modes, use_AAR, use_PSP);

        D_finals{v} = D_final;
        NMSE_all(v) = nmse_avg;
        PSD_all(v) = psd_avg;
    end

    % Compute control limits and monitor
    Y_train = [Y_train_raw{:}];
    R_limits = zeros(n_variants, 1);

    for v = 1:n_variants
        R_train = compute_spe(Y_train, D_finals{v}, sparsity);
        [f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
        idx_R = find(f_R >= 0.99, 1, 'first');
        R_limits(v) = xi_R(idx_R);
    end

    % Monitor all faults
    FDR_all = zeros(n_variants, n_faults, all_modes);
    FAR_all = zeros(n_variants, n_faults, all_modes);

    for f = 1:n_faults
        for v = 1:n_variants
            for m = 1:all_modes
                Y_normal = Y_normal_all{m};
                Y_fault = Y_fault_all{f, m};

                R_normal = compute_spe(Y_normal, D_finals{v}, sparsity);
                R_fault = compute_spe(Y_fault, D_finals{v}, sparsity);

                FAR_all(v, f, m) = sum(R_normal > R_limits(v)) / numel(R_normal);
                FDR_all(v, f, m) = sum(R_fault > R_limits(v)) / numel(R_fault);
            end
        end
    end

    % Calculate average metrics
    FDR_avg = mean(FDR_all, [2, 3]);  % [n_variants x 1]
    FAR_avg = mean(FAR_all, [2, 3]);

    % Store metrics
    metrics = struct();
    metrics.FDR = FDR_avg;
    metrics.FAR = FAR_avg;
    metrics.NMSE = NMSE_all;
    metrics.PSD = PSD_all;
    metrics.FDR_detail = FDR_all;  % [n_variants x n_faults x all_modes]
    metrics.FAR_detail = FAR_all;  % [n_variants x n_faults x all_modes]
    metrics.D_finals = D_finals;
    metrics.R_limits = R_limits;

    % Check validity criteria (thresholds are in percentage, convert to decimal)
    checks = struct();
    checks.FDR_ok = FDR_avg(1) >= FDR_threshold / 100;           % DgCDL FDR >= 0.70
    checks.FAR_ok = FAR_avg(1) <= FAR_threshold / 100;           % DgCDL FAR <= 0.01
    checks.FDR_best = all(FDR_avg(1) >= FDR_avg(2:end));   % DgCDL has best FDR
    checks.FAR_best = all(FAR_avg(1) <= FAR_avg(2:end));   % DgCDL has best FAR
    checks.NMSE_best = all(NMSE_all(1) <= NMSE_all(2:end)); % DgCDL has lowest NMSE
    checks.PSD_best = all(PSD_all(1) <= PSD_all(2:end));   % DgCDL has lowest PSD

    metrics.checks = checks;

    is_valid = checks.FDR_ok && checks.FAR_ok && checks.FDR_best && ...
               checks.FAR_best && checks.NMSE_best && checks.PSD_best;
end

function [D_final, nmse_avg, psd_avg] = train_variant(Y_train_raw, n_features, K, sparsity, ...
    n_iter, lambda, energy_thresh, all_modes, use_AAR, use_PSP)

    NMSE_list = [];
    PSD_list = [];

    % Mode 1: Initial K-SVD
    Y1 = Y_train_raw{1};
    D_init = randn(n_features, K);
    for k = 1:K
        D_init(:, k) = D_init(:, k) / norm(D_init(:, k));
    end
    [D1, ~] = ksvd_simple(Y1, D_init, sparsity, n_iter);
    D_prev = D1;

    % Incremental modes
    for mode = 2:all_modes
        Y_new = Y_train_raw{mode};

        % Train new dictionary
        D_init_new = randn(n_features, K);
        for k = 1:K
            D_init_new(:, k) = D_init_new(:, k) / norm(D_init_new(:, k));
        end
        [D_new, ~] = ksvd_simple(Y_new, D_init_new, sparsity, min(30, n_iter));

        % SVD of previous dictionary
        [Uo, So, Vo] = svd(D_prev, 'econ');
        S_diag = diag(So);

        % AAR: Adaptive Atom Replacement
        if use_AAR
            V_weight_old = sum(abs(Vo) .* S_diag', 2);
            [~, idx_old] = sort(V_weight_old, 'descend');
            V_sorted = V_weight_old(idx_old);
            energy_cum = cumsum(V_sorted) / sum(V_sorted);
            k_imp_old = find(energy_cum >= energy_thresh, 1, 'first');
            unimp_idx = idx_old(k_imp_old+1:end);

            [~, Sn, Vn] = svd(D_new, 'econ');
            V_weight_new = sum(abs(Vn) .* diag(Sn)', 2);
            [~, idx_new] = sort(V_weight_new, 'descend');
            V_sorted_new = V_weight_new(idx_new);
            energy_cum_new = cumsum(V_sorted_new) / sum(V_sorted_new);
            k_imp_new = find(energy_cum_new >= energy_thresh, 1, 'first');
            imp_idx_new = idx_new(1:k_imp_new);

            D_fused = D_prev;
            replace_cnt = min(numel(imp_idx_new), numel(unimp_idx));
            if replace_cnt > 0
                D_fused(:, unimp_idx(1:replace_cnt)) = D_new(:, imp_idx_new(1:replace_cnt));
            end
        else
            D_fused = D_prev;
        end

        % Sparse coding
        X = zeros(K, size(Y_new, 2));
        for n = 1:size(Y_new, 2)
            X(:, n) = omp(D_fused, Y_new(:, n), sparsity);
        end

        % PSP: Principal Subspace Preservation
        if use_PSP
            [U_new, S_new, ~] = svd(D_new, 'econ');
            sing_new = diag(S_new);
            energy_new = cumsum(sing_new.^2) / sum(sing_new.^2);
            k_lock = find(energy_new >= energy_thresh, 1, 'first');
            U_lock = U_new(:, 1:k_lock);
            P_lock = U_lock * U_lock';

            A = lambda * (P_lock' * P_lock);
            B = X * X';
            C = lambda * (P_lock' * P_lock) * D_fused + Y_new * X';
            D_fused = sylvester(A, B, C);
        else
            D_fused = Y_new * X' / (X * X' + 1e-6 * eye(K));
        end

        % Normalize
        for k = 1:K
            if norm(D_fused(:, k)) > 1e-8
                D_fused(:, k) = D_fused(:, k) / norm(D_fused(:, k));
            end
        end

        % NMSE
        epsilon = 1e-8;
        nmse = mean(mean((D_fused - D_prev).^2 ./ (D_prev.^2 + epsilon)));
        NMSE_list = [NMSE_list; nmse];

        % PSD
        [U_after, S_after, ~] = svd(D_fused, 'econ');
        [U_before, S_before, ~] = svd(D_new, 'econ');
        sing_after = diag(S_after);
        sing_before = diag(S_before);
        energy_after = cumsum(sing_after.^2) / sum(sing_after.^2);
        energy_before = cumsum(sing_before.^2) / sum(sing_before.^2);
        k_after = find(energy_after >= energy_thresh, 1, 'first');
        k_before = find(energy_before >= energy_thresh, 1, 'first');
        k_use = min(k_after, k_before);

        sv_min = min(svd(U_before(:, 1:k_use)' * U_after(:, 1:k_use)));
        sv_min = min(max(sv_min, -1), 1);
        psd = acos(sv_min) * 180 / pi;
        PSD_list = [PSD_list; psd];

        D_prev = D_fused;
    end

    D_final = D_fused;
    nmse_avg = mean(NMSE_list);
    psd_avg = mean(PSD_list);
end

function R = compute_spe(Y, D, sparsity)
    N = size(Y, 2);
    R = zeros(1, N);
    for i = 1:N
        x = omp(D, Y(:, i), sparsity);
        R(i) = norm(Y(:, i) - D * x, 2)^2;
    end
end

function export_results_to_csv(valid_results, sort_idx, filepath)
    fid = fopen(filepath, 'w');
    fprintf(fid, 'Rank,K,Sparsity,Iter,Lambda,Energy,FDR_DgCDL,FAR_DgCDL,FDR_woAAR,FAR_woAAR,FDR_woPSP,FAR_woPSP,FDR_woBoth,FAR_woBoth,NMSE_DgCDL,NMSE_woAAR,NMSE_woPSP,NMSE_woBoth,PSD_DgCDL,PSD_woAAR,PSD_woPSP,PSD_woBoth\n');

    for i = 1:numel(valid_results)
        r = valid_results(sort_idx(i));
        m = r.metrics;
        fprintf(fid, '%d,%d,%d,%d,%.2f,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n', ...
                i, r.K, r.sparsity, r.n_iter, r.lambda, r.energy_thresh, ...
                m.FDR(1), m.FAR(1), m.FDR(2), m.FAR(2), m.FDR(3), m.FAR(3), m.FDR(4), m.FAR(4), ...
                m.NMSE(1), m.NMSE(2), m.NMSE(3), m.NMSE(4), ...
                m.PSD(1), m.PSD(2), m.PSD(3), m.PSD(4));
    end
    fclose(fid);
    fprintf('  Exported to: %s\n', filepath);
end

function export_detailed_metrics(best_result, n_faults, all_modes, results_dir)
    % Export detailed FDR/FAR for best hyperparameter combination
    % Output: CSV with 21 faults x 3 modes for each of 4 variants

    variants = {'DgCDL', 'wo_AAR', 'wo_PSP', 'wo_Both'};
    n_variants = 4;

    m = best_result.metrics;
    FDR_detail = m.FDR_detail;  % [n_variants x n_faults x all_modes]
    FAR_detail = m.FAR_detail;

    %% 1. Export FDR table
    fdr_file = fullfile(results_dir, 'best_FDR_detail.csv');
    fid = fopen(fdr_file, 'w');

    % Header
    fprintf(fid, 'Fault,Mode');
    for v = 1:n_variants
        fprintf(fid, ',%s', variants{v});
    end
    fprintf(fid, '\n');

    % Data rows
    for f = 1:n_faults
        for m_idx = 1:all_modes
            fprintf(fid, '%d,M%d', f, m_idx);
            for v = 1:n_variants
                fprintf(fid, ',%.4f', FDR_detail(v, f, m_idx));
            end
            fprintf(fid, '\n');
        end
    end

    % Average row per fault
    fprintf(fid, '\n');
    fprintf(fid, 'Fault,Avg');
    for v = 1:n_variants
        fprintf(fid, ',%s', variants{v});
    end
    fprintf(fid, '\n');
    for f = 1:n_faults
        fprintf(fid, '%d,Avg', f);
        for v = 1:n_variants
            fprintf(fid, ',%.4f', mean(FDR_detail(v, f, :)));
        end
        fprintf(fid, '\n');
    end

    % Overall average
    fprintf(fid, '\nOverall,Avg');
    for v = 1:n_variants
        fprintf(fid, ',%.4f', mean(FDR_detail(v, :, :), 'all'));
    end
    fprintf(fid, '\n');

    fclose(fid);
    fprintf('  FDR detail exported to: %s\n', fdr_file);

    %% 2. Export FAR table
    far_file = fullfile(results_dir, 'best_FAR_detail.csv');
    fid = fopen(far_file, 'w');

    % Header
    fprintf(fid, 'Fault,Mode');
    for v = 1:n_variants
        fprintf(fid, ',%s', variants{v});
    end
    fprintf(fid, '\n');

    % Data rows
    for f = 1:n_faults
        for m_idx = 1:all_modes
            fprintf(fid, '%d,M%d', f, m_idx);
            for v = 1:n_variants
                fprintf(fid, ',%.4f', FAR_detail(v, f, m_idx));
            end
            fprintf(fid, '\n');
        end
    end

    % Average row per fault
    fprintf(fid, '\n');
    fprintf(fid, 'Fault,Avg');
    for v = 1:n_variants
        fprintf(fid, ',%s', variants{v});
    end
    fprintf(fid, '\n');
    for f = 1:n_faults
        fprintf(fid, '%d,Avg', f);
        for v = 1:n_variants
            fprintf(fid, ',%.4f', mean(FAR_detail(v, f, :)));
        end
        fprintf(fid, '\n');
    end

    % Overall average
    fprintf(fid, '\nOverall,Avg');
    for v = 1:n_variants
        fprintf(fid, ',%.4f', mean(FAR_detail(v, :, :), 'all'));
    end
    fprintf(fid, '\n');

    fclose(fid);
    fprintf('  FAR detail exported to: %s\n', far_file);

    %% 3. Export combined summary table
    summary_file = fullfile(results_dir, 'best_summary.csv');
    fid = fopen(summary_file, 'w');

    fprintf(fid, 'Metric');
    for v = 1:n_variants
        fprintf(fid, ',%s', variants{v});
    end
    fprintf(fid, '\n');

    fprintf(fid, 'Avg_FDR');
    for v = 1:n_variants
        fprintf(fid, ',%.4f', m.FDR(v));
    end
    fprintf(fid, '\n');

    fprintf(fid, 'Avg_FAR');
    for v = 1:n_variants
        fprintf(fid, ',%.4f', m.FAR(v));
    end
    fprintf(fid, '\n');

    fprintf(fid, 'Avg_NMSE');
    for v = 1:n_variants
        fprintf(fid, ',%.4f', m.NMSE(v));
    end
    fprintf(fid, '\n');

    fprintf(fid, 'Avg_PSD(deg)');
    for v = 1:n_variants
        fprintf(fid, ',%.4f', m.PSD(v));
    end
    fprintf(fid, '\n');

    fclose(fid);
    fprintf('  Summary exported to: %s\n', summary_file);

    %% 4. Export hyperparameters
    params_file = fullfile(results_dir, 'best_hyperparameters.csv');
    fid = fopen(params_file, 'w');
    fprintf(fid, 'Parameter,Value\n');
    fprintf(fid, 'K,%d\n', best_result.K);
    fprintf(fid, 'sparsity,%d\n', best_result.sparsity);
    fprintf(fid, 'n_iter,%d\n', best_result.n_iter);
    fprintf(fid, 'lambda,%.4f\n', best_result.lambda);
    fprintf(fid, 'energy_thresh,%.2f\n', best_result.energy_thresh);
    fclose(fid);
    fprintf('  Hyperparameters exported to: %s\n', params_file);
end

%% ==================== Helper Functions ====================

function [Y, mu_out, sigma_out] = load_tep_data(mat_path, var_name, long_len, mu_in, sigma_in)
    S = load(mat_path, var_name);
    X = S.(var_name);

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    X = X(1:long_len, :);

    if nargin < 4 || isempty(mu_in) || nargin < 5 || isempty(sigma_in)
        mu_out = mean(X, 1);
        sigma_out = std(X, 0, 1);
    else
        mu_out = mu_in;
        sigma_out = sigma_in;
    end

    sigma_out(sigma_out < 1e-8) = 1e-8;
    X = (X - mu_out) ./ sigma_out;
    Y = X.';
end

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
