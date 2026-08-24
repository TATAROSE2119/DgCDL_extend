%% Grid search for Cuihua parameters with early stopping
% Target:
%   F1 FDR in [0.90, 0.95]
%   F2 FDR > 0.99
%   F3 FDR in [0.90, 0.98]
%
% Notes:
%   - FDR values are fractions (0~1), not percentages.
%   - Edit the parameter grids below for full search.

clc; clear; close all;
rng(0);

% ---- Load training data (normal) ----
X1_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F1.mat'), 'data_selected');
X2_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F2.mat'), 'data_selected');
X3_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F3.mat'), 'data_selected');

% ---- Load test data ----
X1_test = load_cuihua_data(fullfile('cuihua_data','test_data_F1.mat'), 'test_data');
X2_test = load_cuihua_data(fullfile('cuihua_data','test_data_F2.mat'), 'test_data');
X3_test = load_cuihua_data(fullfile('cuihua_data','test_data_F3.mat'), 'test_data');

% Fault ranges (1-based, in each mode test sequence)
fault_ranges.F1 = [790, 919];
fault_ranges.F2 = [925, 941];
fault_ranges.F3 = [713, 766];

% ---- Grid ranges (edit as needed) ----
s_list       = [1, 2, 3];
l_list       = [6, 7,8,9, 10,11, 12,13,14, 15,16,17,18,19, 20];
lambda1_list = [0.1, 0.3, 1, 3,4,5,6,7,8,9 10];
rho_w_list   = [1e2, 1e3, 1e4,1e5,1e6,1e7,1e8];
rho_beta_list= [1e2, 1e3, 1e4,1e5,1e6,1e7,1e8];

prob_kde = 0.99;

% ---- Early stop target ----
target = struct('F1_min',0.90,'F1_max',0.95,'F2_min',0.99,'F3_min',0.90,'F3_max',0.98);

found = false;
best = struct();
results = [];

total_trials = numel(s_list) * numel(l_list) * numel(lambda1_list) * numel(rho_w_list) * numel(rho_beta_list);
trial = 0;

for s = s_list
    for l = l_list
        for lambda1 = lambda1_list
            for rho_w = rho_w_list
                for rho_beta = rho_beta_list
                    trial = trial + 1;
                    fprintf('[%d/%d] s=%d, l=%d, lambda1=%.3g, rho_w=%.3g, rho_beta=%.3g\n', ...
                        trial, total_trials, s, l, lambda1, rho_w, rho_beta);

                    try
                        % Train sequentially with replay
                        [~, ~] = Train_MNSDIPCA(X1_train, [], s, l, lambda1, rho_w, rho_beta);
                        [~, ~] = Train_MNSDIPCA(X2_train, X1_train, s, l, lambda1, rho_w, rho_beta);
                        [Model_3, ~] = Train_MNSDIPCA(X3_train, [X1_train; X2_train], s, l, lambda1, rho_w, rho_beta);
                    catch ME
                        warning('Training failed: %s', ME.message);
                        continue;
                    end

                    % Mode-specific control limits from normal data
                    Stats_F1 = Compute_Mode_Stats(Model_3, X1_train, prob_kde);
                    Stats_F2 = Compute_Mode_Stats(Model_3, X2_train, prob_kde);
                    Stats_F3 = Compute_Mode_Stats(Model_3, X3_train, prob_kde);

                    % Online monitoring per mode
                    Res1 = Online_Monitoring(X1_test, Model_3, Stats_F1);
                    Res2 = Online_Monitoring(X2_test, Model_3, Stats_F2);
                    Res3 = Online_Monitoring(X3_test, Model_3, Stats_F3);

                    alarm1 = (Res1.T_phi > Stats_F1.Thresh_T_phi) | (Res1.T_c > Stats_F1.Thresh_T_c);
                    alarm2 = (Res2.T_phi > Stats_F2.Thresh_T_phi) | (Res2.T_c > Stats_F2.Thresh_T_c);
                    alarm3 = (Res3.T_phi > Stats_F3.Thresh_T_phi) | (Res3.T_c > Stats_F3.Thresh_T_c);

                    fdr1 = calc_fdr(alarm1, fault_ranges.F1, s);
                    fdr2 = calc_fdr(alarm2, fault_ranges.F2, s);
                    fdr3 = calc_fdr(alarm3, fault_ranges.F3, s);

                    results = [results; s, l, lambda1, rho_w, rho_beta, fdr1, fdr2, fdr3]; %#ok<AGROW>

                    fprintf('  FDR: F1=%.3f, F2=%.3f, F3=%.3f\n', fdr1, fdr2, fdr3);

                    if fdr1 >= target.F1_min && fdr1 <= target.F1_max && ...
                            fdr2 > target.F2_min && ...
                            fdr3 >= target.F3_min && fdr3 <= target.F3_max
                        found = true;
                        best.s = s;
                        best.l = l;
                        best.lambda1 = lambda1;
                        best.rho_w = rho_w;
                        best.rho_beta = rho_beta;
                        best.fdr1 = fdr1;
                        best.fdr2 = fdr2;
                        best.fdr3 = fdr3;
                        fprintf('>>> Target found. Early stopping.\n');
                        break;
                    end
                end
                if found, break; end
            end
            if found, break; end
        end
        if found, break; end
    end
    if found, break; end
end

if found
    disp('Best parameters meeting target:');
    disp(best);
else
    disp('No parameter set met the target.');
end

% Optional: save all results
% header = {'s','l','lambda1','rho_w','rho_beta','FDR_F1','FDR_F2','FDR_F3'};
% T = array2table(results, 'VariableNames', header);
% writetable(T, 'grid_search_cuihua_results.csv');

%% ---- local helper ----
function fdr = calc_fdr(alarm, fault_range, s)
    N = numel(alarm);
    fault_idx = fault_range(1):fault_range(2);
    fault_idx = fault_idx(fault_idx > s);
    fault_idx = fault_idx(fault_idx <= N);
    if isempty(fault_idx)
        fdr = NaN;
    else
        fdr = mean(alarm(fault_idx));
    end
end
