%% Evaluate Cuihua dataset (3 modes, concatenated monitoring plot)
% Test data:
%   cuihua_data/test_data_F1.mat
%   cuihua_data/test_data_F2.mat
%   cuihua_data/test_data_F3.mat
%
% Fault ranges (1-based indices in each mode test sequence):
%   F1: [790, 919]
%   F2: [925, 941]
%   F3: [713, 766]

if ~exist('Model_3', 'var')
    error('evaluate_cuihua: run main_cuihua first to get Model_3.');
end

% Load test data (no preprocessing)
X1_test = load_cuihua_data(fullfile('cuihua_data','test_data_F1.mat'), 'test_data');
X2_test = load_cuihua_data(fullfile('cuihua_data','test_data_F2.mat'), 'test_data');
X3_test = load_cuihua_data(fullfile('cuihua_data','test_data_F3.mat'), 'test_data');

% Load normal training data for per-mode control limits
X1_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F1.mat'), 'data_selected');
X2_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F2.mat'), 'data_selected');
X3_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F3.mat'), 'data_selected');

% Fault ranges per mode
fault_ranges.F1 = [790, 919];  % 129 samples
fault_ranges.F2 = [925, 941];  % 16 samples
fault_ranges.F3 = [713, 766];  % 53 samples

% Concatenate test data
N1 = size(X1_test, 1);
N2 = size(X2_test, 1);
N3 = size(X3_test, 1);

idx1 = [1, N1];
idx2 = [idx1(2)+1, idx1(2)+N2];
idx3 = [idx2(2)+1, idx2(2)+N3];

% Per-mode control limits from normal training data (avoid replay bias)
Stats_F1 = Compute_Mode_Stats(Model_3, X1_train, 0.99);
Stats_F2 = Compute_Mode_Stats(Model_3, X2_train, 0.99);
Stats_F3 = Compute_Mode_Stats(Model_3, X3_train, 0.99);

% Online monitoring per mode (use unified model, mode-specific limits)
Res1 = Online_Monitoring(X1_test, Model_3, Stats_F1);
Res2 = Online_Monitoring(X2_test, Model_3, Stats_F2);
Res3 = Online_Monitoring(X3_test, Model_3, Stats_F3);

alarm1 = (Res1.T_phi > Stats_F1.Thresh_T_phi) | (Res1.T_c > Stats_F1.Thresh_T_c);
alarm2 = (Res2.T_phi > Stats_F2.Thresh_T_phi) | (Res2.T_c > Stats_F2.Thresh_T_c);
alarm3 = (Res3.T_phi > Stats_F3.Thresh_T_phi) | (Res3.T_c > Stats_F3.Thresh_T_c);

% Concatenate for plotting
Res.T_phi = [Res1.T_phi; Res2.T_phi; Res3.T_phi];
Res.T_c   = [Res1.T_c; Res2.T_c; Res3.T_c];

s_local = Model_3.s;

% Per-mode FDR/FAR using fault ranges (mode-local indices)
FDR = zeros(3, 1);
FAR = zeros(3, 1);

[FDR(1), FAR(1)] = calc_fdr_far_local(alarm1, fault_ranges.F1, s_local);
[FDR(2), FAR(2)] = calc_fdr_far_local(alarm2, fault_ranges.F2, s_local);
[FDR(3), FAR(3)] = calc_fdr_far_local(alarm3, fault_ranges.F3, s_local);

% Report table
mode_names = {'F1'; 'F2'; 'F3'};
T = table(mode_names, FDR, FAR, 'VariableNames', {'mode','FDR','FAR'});
disp('=== Cuihua FDR/FAR per mode (alarm = T_phi^2 OR T_c^2) ===');
disp(T);

% Save results to CSV
FDR_percent = FDR;
FAR_percent = FAR;
T_out = table(mode_names, FDR_percent, FAR_percent, ...
    'VariableNames', {'mode','FDR_percent','FAR_percent'});
out_path = fullfile(pwd, 'cuihua_FDR_FAR.csv');
writetable(T_out, out_path);
fprintf('Saved CSV: %s\n', out_path);

% Plot concatenated monitoring chart
plot_cuihua_monitoring(Res, Stats_F1, Stats_F2, Stats_F3, idx1, idx2, idx3, fault_ranges);

%% ---- local helpers ----
function [fdr, far] = calc_fdr_far_local(alarm, fault_range, s)
    % fault_range: [start, end] in mode-local indices (1-based)
    N = numel(alarm);
    fault_idx = fault_range(1):fault_range(2);
    normal_idx = [1:fault_range(1)-1, fault_range(2)+1:N];

    fault_idx = fault_idx(fault_idx > s);
    normal_idx = normal_idx(normal_idx > s);

    if isempty(fault_idx)
        fdr = NaN;
    else
        fdr = mean(alarm(fault_idx));
    end

    if isempty(normal_idx)
        far = NaN;
    else
        far = mean(alarm(normal_idx));
    end
end

function plot_cuihua_monitoring(Res, Stats1, Stats2, Stats3, idx1, idx2, idx3, fault_ranges)
    t = (1:numel(Res.T_phi)).';

    figure('Name', 'Cuihua Monitoring (F1+F2+F3)');

    % Dynamic index
    subplot(2,1,1);
    plot(t, Res.T_phi, 'b-', 'LineWidth', 1); hold on;
    plot([idx1(1) idx1(2)], [Stats1.Thresh_T_phi Stats1.Thresh_T_phi], 'r--', 'LineWidth', 1);
    plot([idx2(1) idx2(2)], [Stats2.Thresh_T_phi Stats2.Thresh_T_phi], 'r--', 'LineWidth', 1);
    plot([idx3(1) idx3(2)], [Stats3.Thresh_T_phi Stats3.Thresh_T_phi], 'r--', 'LineWidth', 1);
    title('T_{\phi}^2 (dynamic)');
    xlabel('Sample index');
    ylabel('T_{\phi}^2');
    set(gca, 'YScale', 'log');
    add_markers(idx1, idx2, idx3, fault_ranges);
    hold on;

    % Static index
    subplot(2,1,2);
    plot(t, Res.T_c, 'b-', 'LineWidth', 1); hold on;
    plot([idx1(1) idx1(2)], [Stats1.Thresh_T_c Stats1.Thresh_T_c], 'r--', 'LineWidth', 1);
    plot([idx2(1) idx2(2)], [Stats2.Thresh_T_c Stats2.Thresh_T_c], 'r--', 'LineWidth', 1);
    plot([idx3(1) idx3(2)], [Stats3.Thresh_T_c Stats3.Thresh_T_c], 'r--', 'LineWidth', 1);
    title('T_c^2 (static)');
    xlabel('Sample index');
    ylabel('T_c^2');
    set(gca, 'YScale', 'log');
    add_markers(idx1, idx2, idx3, fault_ranges);
    hold on;
end

function add_markers(idx1, idx2, idx3, fault_ranges)
    y_limits = ylim;

    % Mode boundaries
    xline(idx1(2), '--k', 'LineWidth', 0.5);
    xline(idx2(2), '--k', 'LineWidth', 0.5);

    % Fault ranges
    f1 = [idx1(1) + fault_ranges.F1(1) - 1, idx1(1) + fault_ranges.F1(2) - 1];
    f2 = [idx2(1) + fault_ranges.F2(1) - 1, idx2(1) + fault_ranges.F2(2) - 1];
    f3 = [idx3(1) + fault_ranges.F3(1) - 1, idx3(1) + fault_ranges.F3(2) - 1];

    xline(f1(1), ':r', 'LineWidth', 0.8);
    xline(f1(2), ':r', 'LineWidth', 0.8);
    xline(f2(1), ':r', 'LineWidth', 0.8);
    xline(f2(2), ':r', 'LineWidth', 0.8);
    xline(f3(1), ':r', 'LineWidth', 0.8);
    xline(f3(2), ':r', 'LineWidth', 0.8);

    % Labels
    text(mean(idx1), y_limits(2), 'F1', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
    text(mean(idx2), y_limits(2), 'F2', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
    text(mean(idx3), y_limits(2), 'F3', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
end
