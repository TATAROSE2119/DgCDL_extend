% DMCDL-TE monitoring on TE dataset (M1-M3, 21 faults)
% Uses the final dictionary from DMCDL_learn_D_TE.m and evaluates
% monitoring performance on TE_data for M1/M2/M3.
%
% For each fault f = 1..21 and each mode M* in {M1,M2,M3},
% the test sequence is constructed as:
%   [200 normal samples from d00 , 1000 fault samples from d0f]
% then concatenated in time as M1 -> M2 -> M3 to form one SPE curve.

clear; clc; close all;
rng(42);

% Base directory (DMCDL_TE) and results directory
this_dir    = fileparts(mfilename('fullpath'));
results_dir = fullfile(this_dir, 'results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

% Global default font settings (match single-CNN monitoring plots)
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontWeight', 'bold');
set(0, 'DefaultTextFontSize', 18);

fprintf('========== DMCDL-TE · TE monitoring (M1-M3, 21 faults) ==========\n');

%% 1. Load / train final TE dictionary
fprintf('1. Loading DMCDL-TE final dictionary...\n');

dict_file = fullfile(this_dir, 'D_final_TE_dmcdl.mat');
if exist(dict_file, 'file')
    S = load(dict_file, 'D_final_te');
    D_K = S.D_final_te;
    fprintf('   Loaded final dictionary: %s\n', dict_file);
else
    fprintf('   Dictionary not found: %s, running DMCDL_learn_D_TE.m ...\n', dict_file);
    run(fullfile(this_dir, 'DMCDL_learn_D_TE.m'));
    if ~exist(dict_file, 'file')
        error('monitoring_TE_dmcdl:DictNotFound', ...
              'After running DMCDL_learn_D_TE, %s is still missing.', dict_file);
    end
    S = load(dict_file, 'D_final_te');
    D_K = S.D_final_te;
    fprintf('   Trained and loaded final dictionary: %s\n', dict_file);
end

fprintf('   Dictionary size: %dx%d\n', size(D_K, 1), size(D_K, 2));

% Keep consistent with training
sparsity       = 4;
long_len_train = 1000;  % normal d00 length used for training

% Test sequence per mode: 2000 normal (d00) + 10000 fault (d0*)
% Increased sample sizes for 4 decimal precision in FDR/FAR
n_normal_per_mode = 200;
n_fault_per_mode  = 1000;

%% 2. Locate TE_data root
fprintf('\n2. Locating TE_data directory...\n');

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
    error('monitoring_TE_dmcdl:TEDataNotFound', ...
          'TE_data directory not found within current or 4 parent levels.');
end
fprintf('   TE_data root: %s\n', te_root);

%% 3. Build training set (M1/M2/M3 d00) and estimate SPE limit
fprintf('\n3. Building training set and estimating SPE threshold...\n');

Y_train = [];

mat_M1_00 = fullfile(te_root, 'M1', 'm1d00.mat');
mat_M2_00 = fullfile(te_root, 'M2', 'm2d00.mat');
mat_M3_00 = fullfile(te_root, 'M3', 'm3d00.mat');

[Y_M1_00, mu_M1, sigma_M1] = load_tep_data(mat_M1_00, 'm1d00', long_len_train);
[Y_M2_00, mu_M2, sigma_M2] = load_tep_data(mat_M2_00, 'm2d00', long_len_train);
[Y_M3_00, mu_M3, sigma_M3] = load_tep_data(mat_M3_00, 'm3d00', long_len_train);

Y_train = [Y_M1_00, Y_M2_00, Y_M3_00];  % [features x samples]

fprintf('   Training set size: %dx%d (features x samples)\n', ...
        size(Y_train, 1), size(Y_train, 2));

% OMP encoding + SPE (R statistic)
R_train = zeros(1, size(Y_train, 2));
for i = 1:size(Y_train, 2)
    y = Y_train(:, i);
    x = omp(D_K, y, sparsity);
    R_train(i) = norm(y - D_K * x, 2)^2;
end

% KDE-based 99% control limit
alpha = 0.01;
[f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
idx_R = find(f_R >= 1 - alpha, 1, 'first');
R_limit = xi_R(idx_R);

fprintf('   #training samples: %d\n', numel(R_train));
fprintf('   R_train range: [%.6f, %.6f]\n', min(R_train), max(R_train));
fprintf('   SPE control limit (99%%): %.6f\n', R_limit);

%% 4. Monitoring for 21 faults with per-mode 200 normal + 1000 fault
fprintf('\n4. Monitoring 21 faults (per mode: 200 normal + 1000 fault, M1->M2->M3)...\n');

n_faults = 21;
R_fault_all = cell(n_faults, 1);
fault_alarm_ratio = zeros(n_faults, 1);
mode_lengths = zeros(n_faults, 3);   % per-fault per-mode sequence length

for f = 1:n_faults
    fprintf('   Fault %02d: loading M1/M2/M3 data...\n', f);
    fault_id = sprintf('%02d', f);

    % Variable names for fault runs
    var_M1 = ['m1d' fault_id];
    var_M2 = ['m2d' fault_id];
    var_M3 = ['m3d' fault_id];

    mat_M1 = fullfile(te_root, 'M1', [var_M1 '.mat']);
    mat_M2 = fullfile(te_root, 'M2', [var_M2 '.mat']);
    mat_M3 = fullfile(te_root, 'M3', [var_M3 '.mat']);

    % Per-mode sequence: 200 normal d00 + 1000 fault d0*
    Y_M1_normal = Y_M1_00(:, 1:n_normal_per_mode);
    Y_M2_normal = Y_M2_00(:, 1:n_normal_per_mode);
    Y_M3_normal = Y_M3_00(:, 1:n_normal_per_mode);

    Y_M1_fault = load_tep_data(mat_M1, var_M1, n_fault_per_mode, mu_M1, sigma_M1);
    Y_M2_fault = load_tep_data(mat_M2, var_M2, n_fault_per_mode, mu_M2, sigma_M2);
    Y_M3_fault = load_tep_data(mat_M3, var_M3, n_fault_per_mode, mu_M3, sigma_M3);

    Y_M1 = [Y_M1_normal, Y_M1_fault];
    Y_M2 = [Y_M2_normal, Y_M2_fault];
    Y_M3 = [Y_M3_normal, Y_M3_fault];

    % Time concatenation: M1 -> M2 -> M3
    Y_fault = [Y_M1, Y_M2, Y_M3];  % [features x samples]

    n1 = size(Y_M1, 2);  % expected 1200
    n2 = size(Y_M2, 2);
    n3 = size(Y_M3, 2);
    mode_lengths(f, :) = [n1, n2, n3];

    fprintf('      M1: %d samples, M2: %d, M3: %d, total: %d\n', ...
            n1, n2, n3, size(Y_fault, 2));

    % SPE over concatenated sequence
    R_fault = zeros(1, size(Y_fault, 2));
    for i = 1:size(Y_fault, 2)
        y = Y_fault(:, i);
        x = omp(D_K, y, sparsity);
        R_fault(i) = norm(y - D_K * x, 2)^2;
    end
    R_fault_all{f} = R_fault;

    % Overall alarm ratio for this fault
    n_total = numel(R_fault);
    n_alarm = sum(R_fault > R_limit);
    fault_alarm_ratio(f) = n_alarm / max(n_total, 1);

    fprintf('      Fault %02d alarm ratio: %.4f (%d / %d)\n', ...
            f, fault_alarm_ratio(f), n_alarm, n_total);

    % Plot monitoring curve (styled to match single-CNN monitoring plots)
    xs = 1:numel(R_fault);
    fig = figure('Name', sprintf('Fault %02d', f), 'Position', [0 100 1800 700]);
    p1 = plot(xs, R_fault, 'LineWidth', 3, 'DisplayName', 'SPE Statistics', 'Color', '#390099');
    hold on;
    p2 = yline(R_limit, '--', 'LineWidth', 3, 'DisplayName', 'Control Limit', 'Color', '#FF0054');

    ylims = ylim;
    p3 = [];
    offsets = cumsum([n1 n2 n3]);
    offset = 0;
    for k = 1:numel(offsets)
        Lm = offsets(k) - offset;
        n_norm = min(n_normal_per_mode, Lm);
        if Lm > n_norm
            fstart = offset + n_norm + 1;
            fend = offset + Lm;
            p3 = patch([fstart fend fend fstart], ...
                       [ylims(1) ylims(1) ylims(2) ylims(2)], ...
                       [255 84 0] / 255, 'FaceAlpha', 0.2, ...
                       'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
        end
        offset = offsets(k);
    end

    y_text = ylims(2) - 0.02 * (ylims(2) - ylims(1));
    for k = 1:numel(offsets)
        seg_start = 1;
        if k > 1
            seg_start = offsets(k - 1) + 1;
        end
        seg_end = offsets(k);
        Lm = seg_end - seg_start + 1;
        n_norm = min(n_normal_per_mode, Lm);
        idx_normal = seg_start + (0:n_norm-1);
        idx_fault = seg_start + (n_norm:Lm-1);
        idx_normal = idx_normal(idx_normal >= 1 & idx_normal <= numel(R_fault));
        idx_fault = idx_fault(idx_fault >= 1 & idx_fault <= numel(R_fault));

        Rn = R_fault(idx_normal);
        Rm = R_fault(idx_fault);
        far = sum(Rn > R_limit) / max(numel(Rn), 1);
        fdr = sum(Rm > R_limit) / max(numel(Rm), 1);

        label = sprintf('FDR=%.4f , FAR=%.4f', fdr, far);
        x_pos = (seg_start + seg_end) / 2;
        text(x_pos, y_text, label, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'top', 'FontSize', 16, ...
            'Color', [0.2 0.2 0.2], 'Interpreter', 'none', 'FontWeight', 'bold');
    end

    p4 = [];
    for k = 1:numel(offsets) - 1
        p4 = xline(offsets(k), 'k--', 'LineWidth', 5, 'Color', '#FFBD00', ...
            'DisplayName', 'Mode Boundary');
    end

    xlabel('Samples');
    ylabel('SPE');
    grid off;
    legend_items = [p1 p2];
    if ~isempty(p3)
        legend_items(end + 1) = p3; %#ok<AGROW>
    end
    if ~isempty(p4)
        legend_items(end + 1) = p4; %#ok<AGROW>
    end
    legend(legend_items, 'Location', 'northeast');

    % Save figure into DMCDL_TE/results
    fname_fig = fullfile(results_dir, sprintf('dmcdl_te_fault%02d_SPE.fig', f));
    fname_png = fullfile(results_dir, sprintf('dmcdl_te_fault%02d_SPE.png', f));
    saveas(fig, fname_fig);
    saveas(fig, fname_png);
    fprintf('      Figure saved: %s\n', fname_fig);
    fprintf('      Figure saved: %s\n', fname_png);
end

%% 5. Compute FAR/FDR per fault and mode, and export table
fprintf('\n5. Computing FAR/FDR per fault and mode...\n');

n_modes = 3;

rows = n_faults * n_modes;
fault_ids = zeros(rows, 1);
mode_labels = cell(rows, 1);
FDR_DMCDL = zeros(rows, 1);
FAR_DMCDL = zeros(rows, 1);
FDR_GILDL = nan(rows, 1);
FAR_GILDL = nan(rows, 1);

for f = 1:n_faults
    Rf = R_fault_all{f};
    Lmodes = mode_lengths(f, :);
    if sum(Lmodes) ~= numel(Rf)
        warning('Fault %d: sum(mode_lengths)=%d does not match length(R)=%d. Using mode_lengths anyway.', ...
                f, sum(Lmodes), numel(Rf));
    end

    start_idx = 1;
    for m = 1:n_modes
        row = (f - 1) * n_modes + m;
        fault_ids(row)    = f;
        mode_labels{row}  = sprintf('M%d', m);

        Lm = Lmodes(m);                 % total length of this mode for fault f
        n_norm = min(n_normal_per_mode, Lm);
        idx_normal = start_idx + (0:n_norm-1);
        idx_fault  = start_idx + (n_norm:Lm-1);

        idx_normal = idx_normal(idx_normal >= 1 & idx_normal <= numel(Rf));
        idx_fault  = idx_fault(idx_fault   >= 1 & idx_fault   <= numel(Rf));

        Rn = Rf(idx_normal);
        Rm = Rf(idx_fault);

        FAR_DMCDL(row) = sum(Rn > R_limit) / max(numel(Rn), 1);
        FDR_DMCDL(row) = sum(Rm > R_limit) / max(numel(Rm), 1);

        start_idx = start_idx + Lm;
    end
end

% Optionally load GILDL-TE monitoring results for comparison
gildl_dir  = fullfile(fileparts(this_dir), 'GILDL_TE');
gildl_file = fullfile(gildl_dir, 'gildl_te_monitoring_results.mat');
if exist(gildl_file, 'file') == 2
    Sg = load(gildl_file, 'gildl_te_monitoring_results');
    gl_res = Sg.gildl_te_monitoring_results;
    R_limit_gl = gl_res.R_limit;
    R_fault_gl = gl_res.R_fault_all;

    if numel(R_fault_gl) >= n_faults
        for f = 1:n_faults
            Rg = R_fault_gl{f};
            Lmodes = mode_lengths(f, :);
            if sum(Lmodes) ~= numel(Rg)
                warning('GILDL-TE: fault %d length mismatch (sum(mode_lengths)=%d, length(R)=%d). Using mode_lengths anyway.', ...
                        f, sum(Lmodes), numel(Rg));
            end
            start_idx = 1;
            for m = 1:n_modes
                row = (f - 1) * n_modes + m;

                Lm = Lmodes(m);
                n_norm = min(n_normal_per_mode, Lm);
                idx_normal = start_idx + (0:n_norm-1);
                idx_fault  = start_idx + (n_norm:Lm-1);

                idx_normal = idx_normal(idx_normal >= 1 & idx_normal <= numel(Rg));
                idx_fault  = idx_fault(idx_fault   >= 1 & idx_fault   <= numel(Rg));

                Rn = Rg(idx_normal);
                Rm = Rg(idx_fault);

                FAR_GILDL(row) = sum(Rn > R_limit_gl) / max(numel(Rn), 1);
                FDR_GILDL(row) = sum(Rm > R_limit_gl) / max(numel(Rm), 1);

                start_idx = start_idx + Lm;
            end
        end
    else
        warning('GILDL-TE monitoring results contain fewer faults than DMCDL-TE.');
    end
else
    fprintf('GILDL-TE monitoring results not found. GILDL columns will be NaN.\n');
end

% Build table and save as CSV (round to 4 decimal places)
FDR_FAR_table = table(fault_ids, mode_labels, ...
                      round(FDR_DMCDL, 4), round(FAR_DMCDL, 4), ...
                      round(FDR_GILDL, 4), round(FAR_GILDL, 4), ...
                      'VariableNames', {'fault_id','mode', ...
                                        'FDR_DMCDL','FAR_DMCDL', ...
                                        'FDR_GILDL','FAR_GILDL'});

csv_file = fullfile(results_dir, 'FDR_FAR_table_TE.csv');
% Write CSV with 4 decimal places using fprintf for precise formatting
fid = fopen(csv_file, 'w');
fprintf(fid, 'fault_id,mode,FDR_DMCDL,FAR_DMCDL,FDR_GILDL,FAR_GILDL\n');
for i = 1:length(fault_ids)
    fprintf(fid, '%d,%s,%.4f,%.4f,%.4f,%.4f\n', ...
        fault_ids(i), mode_labels{i}, ...
        round(FDR_DMCDL(i), 4), round(FAR_DMCDL(i), 4), ...
        round(FDR_GILDL(i), 4), round(FAR_GILDL(i), 4));
end
fclose(fid);
fprintf('   FAR/FDR table saved to: %s\n', csv_file);

%% 5.1 Compute average FAR and FDR
fprintf('\n5.1 Computing average FAR and FDR...\n');

% Compute averages for DMCDL
avg_FDR_DMCDL = mean(FDR_DMCDL);
avg_FAR_DMCDL = mean(FAR_DMCDL);
std_FDR_DMCDL = std(FDR_DMCDL);
std_FAR_DMCDL = std(FAR_DMCDL);

fprintf('   DMCDL-TE:\n');
fprintf('      Average FDR: %.4f (std: %.4f)\n', avg_FDR_DMCDL, std_FDR_DMCDL);
fprintf('      Average FAR: %.4f (std: %.4f)\n', avg_FAR_DMCDL, std_FAR_DMCDL);

% Compute averages for GILDL (if available)
gildl_available = any(~isnan(FDR_GILDL));
if gildl_available
    avg_FDR_GILDL = mean(FDR_GILDL(~isnan(FDR_GILDL)));
    avg_FAR_GILDL = mean(FAR_GILDL(~isnan(FAR_GILDL)));
    std_FDR_GILDL = std(FDR_GILDL(~isnan(FDR_GILDL)));
    std_FAR_GILDL = std(FAR_GILDL(~isnan(FAR_GILDL)));

    fprintf('   GILDL-TE:\n');
    fprintf('      Average FDR: %.4f (std: %.4f)\n', avg_FDR_GILDL, std_FDR_GILDL);
    fprintf('      Average FAR: %.4f (std: %.4f)\n', avg_FAR_GILDL, std_FAR_GILDL);
end

% Create summary statistics table (round to 4 decimal places)
summary_stats = table();
summary_stats.Method = {'DMCDL-TE'};
summary_stats.avg_FDR = round(avg_FDR_DMCDL, 4);
summary_stats.std_FDR = round(std_FDR_DMCDL, 4);
summary_stats.avg_FAR = round(avg_FAR_DMCDL, 4);
summary_stats.std_FAR = round(std_FAR_DMCDL, 4);

if gildl_available
    summary_stats = [summary_stats; table({'GILDL-TE'}, round(avg_FDR_GILDL, 4), round(std_FDR_GILDL, 4), ...
                                          round(avg_FAR_GILDL, 4), round(std_FAR_GILDL, 4), ...
                                          'VariableNames', {'Method','avg_FDR','std_FDR','avg_FAR','std_FAR'})];
end

summary_csv = fullfile(results_dir, 'FDR_FAR_summary_TE.csv');
writetable(summary_stats, summary_csv);
fprintf('   Summary statistics saved to: %s\n', summary_csv);

%% 6. Save monitoring results (still in DMCDL_TE)
fprintf('\n6. Saving monitoring results...\n');

dmcdl_te_monitoring_results = struct();
dmcdl_te_monitoring_results.method            = 'DMCDL_TE';
dmcdl_te_monitoring_results.dictionary_size   = size(D_K);
dmcdl_te_monitoring_results.sparsity          = sparsity;
dmcdl_te_monitoring_results.R_limit           = R_limit;
dmcdl_te_monitoring_results.R_train           = R_train;
dmcdl_te_monitoring_results.alpha             = alpha;
dmcdl_te_monitoring_results.R_fault_all       = R_fault_all;
dmcdl_te_monitoring_results.fault_alarm_ratio = fault_alarm_ratio;
dmcdl_te_monitoring_results.n_normal_per_mode = n_normal_per_mode;
dmcdl_te_monitoring_results.n_fault_per_mode  = n_fault_per_mode;
dmcdl_te_monitoring_results.FDR_DMCDL         = FDR_DMCDL;
dmcdl_te_monitoring_results.FAR_DMCDL         = FAR_DMCDL;
dmcdl_te_monitoring_results.FDR_GILDL         = FDR_GILDL;
dmcdl_te_monitoring_results.FAR_GILDL         = FAR_GILDL;
dmcdl_te_monitoring_results.FDR_FAR_table     = FDR_FAR_table;
dmcdl_te_monitoring_results.avg_FDR_DMCDL     = avg_FDR_DMCDL;
dmcdl_te_monitoring_results.avg_FAR_DMCDL     = avg_FAR_DMCDL;
dmcdl_te_monitoring_results.std_FDR_DMCDL     = std_FDR_DMCDL;
dmcdl_te_monitoring_results.std_FAR_DMCDL     = std_FAR_DMCDL;
if gildl_available
    dmcdl_te_monitoring_results.avg_FDR_GILDL = avg_FDR_GILDL;
    dmcdl_te_monitoring_results.avg_FAR_GILDL = avg_FAR_GILDL;
    dmcdl_te_monitoring_results.std_FDR_GILDL = std_FDR_GILDL;
    dmcdl_te_monitoring_results.std_FAR_GILDL = std_FAR_GILDL;
end
dmcdl_te_monitoring_results.summary_stats     = summary_stats;

save(fullfile(this_dir, 'dmcdl_te_monitoring_results.mat'), ...
     'dmcdl_te_monitoring_results');
fprintf('   Results saved to: %s\n', ...
        fullfile(this_dir, 'dmcdl_te_monitoring_results.mat'));

%% 7. Display final summary
fprintf('\n========== DMCDL-TE Monitoring Summary ==========\n');
fprintf('Overall Performance Metrics (DMCDL-TE):\n');
fprintf('  Average FDR: %.4f ± %.4f\n', avg_FDR_DMCDL, std_FDR_DMCDL);
fprintf('  Average FAR: %.4f ± %.4f\n', avg_FAR_DMCDL, std_FAR_DMCDL);
if gildl_available
    fprintf('\nComparison with GILDL-TE:\n');
    fprintf('  GILDL Average FDR: %.4f ± %.4f\n', avg_FDR_GILDL, std_FDR_GILDL);
    fprintf('  GILDL Average FAR: %.4f ± %.4f\n', avg_FAR_GILDL, std_FAR_GILDL);
end
fprintf('==========================================\n\n');

fprintf('========== DMCDL-TE monitoring finished ==========\n');

%% Local helper: TE data loading & preprocessing
function [Y, mu_out, sigma_out] = load_tep_data(mat_path, var_name, long_len, mu_in, sigma_in)
    % Load specified variable from TE .mat file and:
    % 1) delete columns 46, 50, 53:end (matching Python 45,49,52:end),
    % 2) truncate to first long_len time points,
    % 3) standardize each variable with training statistics,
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

    % Standardization (use provided stats if available)
    if nargin < 4 || isempty(mu_in) || nargin < 5 || isempty(sigma_in)
        mu_out = mean(X, 1);
        sigma_out = std(X, 0, 1);
    else
        mu_out = mu_in;
        sigma_out = sigma_in;
    end

    mu_out = reshape(mu_out, 1, []);
    sigma_out = reshape(sigma_out, 1, []);
    if numel(mu_out) ~= size(X, 2) || numel(sigma_out) ~= size(X, 2)
        error('monitoring_TE_dmcdl:StdStatsSizeMismatch', ...
              'mu/sigma size does not match feature dimension after preprocessing.');
    end
    sigma_out(sigma_out < 1e-8) = 1e-8;
    X = (X - mu_out) ./ sigma_out;

    % [features x samples]
    Y = X.';
end
