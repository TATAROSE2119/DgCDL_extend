%% Plot Cuihua Monitoring Results with Styled Format
% This script generates styled monitoring plots for Cuihua dataset
% Style: concatenated modes, log scale, fault zones, FDR/FAR labels
%
% Prerequisites: Run main_cuihua.m and evaluate_cuihua.m first to get
%   Model_3, Stats_F1, Stats_F2, Stats_F3, Res1, Res2, Res3

clear; clc; close all;

%% ========== Run Training and Evaluation First ==========
fprintf('=== Running main_cuihua.m ===\n');
run('main_cuihua.m');

fprintf('\n=== Running evaluate_cuihua.m ===\n');
% Load test data
X1_test = load_cuihua_data(fullfile('cuihua_data','test_data_F1.mat'), 'test_data');
X2_test = load_cuihua_data(fullfile('cuihua_data','test_data_F2.mat'), 'test_data');
X3_test = load_cuihua_data(fullfile('cuihua_data','test_data_F3.mat'), 'test_data');

% Load training data for per-mode control limits
X1_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F1.mat'), 'data_selected');
X2_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F2.mat'), 'data_selected');
X3_train = load_cuihua_data(fullfile('cuihua_data','data_selected_F3.mat'), 'data_selected');

% Fault ranges per mode (1-based indices in each mode)
fault_ranges.F1 = [790, 919];
fault_ranges.F2 = [925, 941];
fault_ranges.F3 = [713, 766];

% Per-mode control limits
Stats_F1 = Compute_Mode_Stats(Model_3, X1_train, 0.99);
Stats_F2 = Compute_Mode_Stats(Model_3, X2_train, 0.99);
Stats_F3 = Compute_Mode_Stats(Model_3, X3_train, 0.99);

% Record lengths
N1 = size(X1_test, 1);
N2 = size(X2_test, 1);
N3 = size(X3_test, 1);
seg_len = [N1, N2, N3];
offsets = cumsum(seg_len);

%% ========== Continuous Monitoring (Concatenated Data) ==========
% Concatenate all test data for continuous monitoring
X_all_test = [X1_test; X2_test; X3_test];

% Use Stats_F1 for monitoring (or create a unified Stats)
% The actual thresholds will be plotted per-mode
Res_all = Online_Monitoring(X_all_test, Model_3, Stats_F1);

T_phi_all = Res_all.T_phi(:);
T_c_all = Res_all.T_c(:);

%% ========== Compute FDR/FAR (per mode, using mode-specific thresholds) ==========
s_local = Model_3.s;

% Extract per-mode results for FDR/FAR calculation
T_phi_1 = T_phi_all(1:N1);
T_phi_2 = T_phi_all(N1+1:N1+N2);
T_phi_3 = T_phi_all(N1+N2+1:end);

T_c_1 = T_c_all(1:N1);
T_c_2 = T_c_all(N1+1:N1+N2);
T_c_3 = T_c_all(N1+N2+1:end);

% Combined alarm (OR logic) for overall FDR/FAR
alarm1 = (T_phi_1 > Stats_F1.Thresh_T_phi) | (T_c_1 > Stats_F1.Thresh_T_c);
alarm2 = (T_phi_2 > Stats_F2.Thresh_T_phi) | (T_c_2 > Stats_F2.Thresh_T_c);
alarm3 = (T_phi_3 > Stats_F3.Thresh_T_phi) | (T_c_3 > Stats_F3.Thresh_T_c);

[FDR_F1, FAR_F1] = calc_fdr_far(alarm1, fault_ranges.F1, s_local);
[FDR_F2, FAR_F2] = calc_fdr_far(alarm2, fault_ranges.F2, s_local);
[FDR_F3, FAR_F3] = calc_fdr_far(alarm3, fault_ranges.F3, s_local);

FDR_vals = [FDR_F1; FDR_F2; FDR_F3];
FAR_vals = [FAR_F1; FAR_F2; FAR_F3];

% Separate alarm for T_phi only
alarm_phi_1 = (T_phi_1 > Stats_F1.Thresh_T_phi);
alarm_phi_2 = (T_phi_2 > Stats_F2.Thresh_T_phi);
alarm_phi_3 = (T_phi_3 > Stats_F3.Thresh_T_phi);

[FDR_phi_F1, FAR_phi_F1] = calc_fdr_far(alarm_phi_1, fault_ranges.F1, s_local);
[FDR_phi_F2, FAR_phi_F2] = calc_fdr_far(alarm_phi_2, fault_ranges.F2, s_local);
[FDR_phi_F3, FAR_phi_F3] = calc_fdr_far(alarm_phi_3, fault_ranges.F3, s_local);

FDR_phi_vals = [FDR_phi_F1; FDR_phi_F2; FDR_phi_F3];
FAR_phi_vals = [FAR_phi_F1; FAR_phi_F2; FAR_phi_F3];

% Separate alarm for T_c only
alarm_c_1 = (T_c_1 > Stats_F1.Thresh_T_c);
alarm_c_2 = (T_c_2 > Stats_F2.Thresh_T_c);
alarm_c_3 = (T_c_3 > Stats_F3.Thresh_T_c);

[FDR_c_F1, FAR_c_F1] = calc_fdr_far(alarm_c_1, fault_ranges.F1, s_local);
[FDR_c_F2, FAR_c_F2] = calc_fdr_far(alarm_c_2, fault_ranges.F2, s_local);
[FDR_c_F3, FAR_c_F3] = calc_fdr_far(alarm_c_3, fault_ranges.F3, s_local);

FDR_c_vals = [FDR_c_F1; FDR_c_F2; FDR_c_F3];
FAR_c_vals = [FAR_c_F1; FAR_c_F2; FAR_c_F3];

fprintf('\n=== FDR/FAR Results (Combined) ===\n');
fprintf('F1: FDR=%.2f%%, FAR=%.2f%%\n', FDR_F1*100, FAR_F1*100);
fprintf('F2: FDR=%.2f%%, FAR=%.2f%%\n', FDR_F2*100, FAR_F2*100);
fprintf('F3: FDR=%.2f%%, FAR=%.2f%%\n', FDR_F3*100, FAR_F3*100);

fprintf('\n=== FDR/FAR Results (T_phi only) ===\n');
fprintf('F1: FDR=%.2f%%, FAR=%.2f%%\n', FDR_phi_F1*100, FAR_phi_F1*100);
fprintf('F2: FDR=%.2f%%, FAR=%.2f%%\n', FDR_phi_F2*100, FAR_phi_F2*100);
fprintf('F3: FDR=%.2f%%, FAR=%.2f%%\n', FDR_phi_F3*100, FAR_phi_F3*100);

fprintf('\n=== FDR/FAR Results (T_c only) ===\n');
fprintf('F1: FDR=%.2f%%, FAR=%.2f%%\n', FDR_c_F1*100, FAR_c_F1*100);
fprintf('F2: FDR=%.2f%%, FAR=%.2f%%\n', FDR_c_F2*100, FAR_c_F2*100);
fprintf('F3: FDR=%.2f%%, FAR=%.2f%%\n', FDR_c_F3*100, FAR_c_F3*100);

%% ========== Handle zeros for log scale ==========
% Replace zeros with NaN (first s samples are 0 due to VAR initialization)
T_phi_all(T_phi_all == 0) = NaN;
T_c_all(T_c_all == 0) = NaN;

% Fault ranges in global indices
fault_global = zeros(3, 2);
fault_global(1, :) = fault_ranges.F1;
fault_global(2, :) = fault_ranges.F2 + offsets(1);
fault_global(3, :) = fault_ranges.F3 + offsets(2);

%% ========== Global Plot Settings ==========
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontSize', 18);

% Color scheme
color_line = '#390099';      % Deep purple for statistics line
color_limit = '#FF0054';     % Red for control limit
color_fault = [255 84 0]/255; % Orange for fault zone
color_boundary = '#FFBD00';  % Yellow for mode boundary

%% ========== Create Output Directory ==========
out_dir = fullfile(pwd, 'cuihua_plots');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

%% ========== Plot T_phi^2 (Dynamic Index) ==========
CL_T_phi = [Stats_F1.Thresh_T_phi, Stats_F2.Thresh_T_phi, Stats_F3.Thresh_T_phi];

fig1 = figure('Name', 'T_phi^2 Monitoring', 'Position', [0 100 1800 700]);
xs = 1:numel(T_phi_all);

% Main statistics line
p1 = plot(xs, T_phi_all, 'LineWidth', 3, 'DisplayName', '$T_{\phi}^2$ Statistics', 'Color', color_line);
hold on;
set(gca, 'YScale', 'log');

% Per-mode control limits
p2 = plot([1, offsets(1)], [CL_T_phi(1), CL_T_phi(1)], '--', 'LineWidth', 3, 'Color', color_limit);
plot([offsets(1)+1, offsets(2)], [CL_T_phi(2), CL_T_phi(2)], '--', 'LineWidth', 3, 'Color', color_limit);
plot([offsets(2)+1, offsets(3)], [CL_T_phi(3), CL_T_phi(3)], '--', 'LineWidth', 3, 'Color', color_limit);

% Shade fault zones
ylims = ylim;
p3 = [];
for i = 1:3
    fs = fault_global(i, 1);
    fe = fault_global(i, 2);
    p3 = patch([fs, fe, fe, fs], [ylims(1), ylims(1), ylims(2), ylims(2)], ...
              color_fault, 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
    uistack(p3, 'bottom');
end

% Mode boundaries
p4 = [];
for i = 1:numel(offsets)-1
    p4 = xline(offsets(i), '--', 'LineWidth', 5, 'Color', color_boundary, 'DisplayName', 'Mode Boundary');
end

% FDR/FAR labels
ylims = ylim;
y_text = ylims(2) * 0.7;
mode_names = {'F1', 'F2', 'F3'};
for k = 1:3
    seg_start = 1;
    if k > 1
        seg_start = offsets(k-1) + 1;
    end
    seg_end = offsets(k);

    label = sprintf('FDR=%.2f%%, FAR=%.2f%%',FDR_phi_vals(k)*100, FAR_phi_vals(k)*100);
    x_pos = (seg_start + seg_end) / 2;
    text(x_pos, y_text, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', 16, 'Color', [0.2 0.2 0.2], 'FontWeight', 'bold');
end

xlabel('Samples');
ylabel('$T_{\phi}^2$', 'Interpreter', 'latex');
title('Dynamic Monitoring Index $T_{\phi}^2$', 'Interpreter', 'latex');
xlim([1, offsets(end)]);
grid off;

% Legend
handles = [p1, p2];
labels = {'$T_{\phi}^2$ Statistics', 'Control Limit'};
if ~isempty(p3), handles(end+1) = p3; labels{end+1} = 'Fault Zone'; end
if ~isempty(p4), handles(end+1) = p4; labels{end+1} = 'Mode Boundary'; end
legend(handles, labels, 'Location', 'northwest', 'Interpreter', 'latex');

% Save
saveas(fig1, fullfile(out_dir, 'cuihua_T_phi_styled.fig'));
saveas(fig1, fullfile(out_dir, 'cuihua_T_phi_styled.png'));
fprintf('Saved: %s\n', fullfile(out_dir, 'cuihua_T_phi_styled.png'));

%% ========== Plot T_c^2 (Static Index) ==========
CL_T_c = [Stats_F1.Thresh_T_c, Stats_F2.Thresh_T_c, Stats_F3.Thresh_T_c];

fig2 = figure('Name', 'T_c^2 Monitoring', 'Position', [0 100 1800 700]);

% Main statistics line
p1 = plot(xs, T_c_all, 'LineWidth', 3, 'DisplayName', '$T_c^2$ Statistics', 'Color', color_line);
hold on;
set(gca, 'YScale', 'log');

% Per-mode control limits
p2 = plot([1, offsets(1)], [CL_T_c(1), CL_T_c(1)], '--', 'LineWidth', 3, 'Color', color_limit);
plot([offsets(1)+1, offsets(2)], [CL_T_c(2), CL_T_c(2)], '--', 'LineWidth', 3, 'Color', color_limit);
plot([offsets(2)+1, offsets(3)], [CL_T_c(3), CL_T_c(3)], '--', 'LineWidth', 3, 'Color', color_limit);

% Shade fault zones
ylims = ylim;
p3 = [];
for i = 1:3
    fs = fault_global(i, 1);
    fe = fault_global(i, 2);
    p3 = patch([fs, fe, fe, fs], [ylims(1), ylims(1), ylims(2), ylims(2)], ...
              color_fault, 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
    uistack(p3, 'bottom');
end

% Mode boundaries
p4 = [];
for i = 1:numel(offsets)-1
    p4 = xline(offsets(i), '--', 'LineWidth', 5, 'Color', color_boundary, 'DisplayName', 'Mode Boundary');
end

% FDR/FAR labels
ylims = ylim;
y_text = ylims(2) * 0.7;
for k = 1:3
    seg_start = 1;
    if k > 1
        seg_start = offsets(k-1) + 1;
    end
    seg_end = offsets(k);

    label = sprintf('FDR=%.2f%%, FAR=%.2f%%', FDR_c_vals(k)*100, FAR_c_vals(k)*100);
    x_pos = (seg_start + seg_end) / 2;
    text(x_pos, y_text, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', 16, 'Color', [0.2 0.2 0.2], 'FontWeight', 'bold');
end

xlabel('Samples');
ylabel('$T_c^2$', 'Interpreter', 'latex');
title('Static Monitoring Index $T_c^2$', 'Interpreter', 'latex');
xlim([1, offsets(end)]);
grid off;

% Legend
handles = [p1, p2];
labels = {'$T_c^2$ Statistics', 'Control Limit'};
if ~isempty(p3), handles(end+1) = p3; labels{end+1} = 'Fault Zone'; end
if ~isempty(p4), handles(end+1) = p4; labels{end+1} = 'Mode Boundary'; end
legend(handles, labels, 'Location', 'northwest', 'Interpreter', 'latex');

% Save
saveas(fig2, fullfile(out_dir, 'cuihua_T_c_styled.fig'));
saveas(fig2, fullfile(out_dir, 'cuihua_T_c_styled.png'));
fprintf('Saved: %s\n', fullfile(out_dir, 'cuihua_T_c_styled.png'));

%% ========== Combined Figure (Subplots) ==========
fig3 = figure('Name', 'Cuihua Combined Monitoring', 'Position', [0 100 1800 700]);

% Top: T_phi^2
subplot(2, 1, 1);
p0=plot(xs, T_phi_all, 'LineWidth', 3, 'Color', color_line,'DisplayName','Statistics'); hold on;
set(gca, 'YScale', 'log');
p1=plot([1, offsets(1)], [CL_T_phi(1), CL_T_phi(1)], '--', 'LineWidth', 3, 'Color', color_limit,'DisplayName','Control Limit');
plot([offsets(1)+1, offsets(2)], [CL_T_phi(2), CL_T_phi(2)], '--', 'LineWidth', 3, 'Color', color_limit);
plot([offsets(2)+1, offsets(3)], [CL_T_phi(3), CL_T_phi(3)], '--', 'LineWidth', 3, 'Color', color_limit);
ylims = ylim;
for i = 1:3
    fs = fault_global(i, 1); fe = fault_global(i, 2);
    p2 = patch([fs, fe, fe, fs], [ylims(1), ylims(1), ylims(2), ylims(2)], ...
              color_fault, 'FaceAlpha', 0.2, 'EdgeColor', 'none','DisplayName','Fault Zone');
    uistack(p2, 'bottom');
end
for i = 1:numel(offsets)-1
    p3 = xline(offsets(i), '--', 'LineWidth', 5, 'Color', color_boundary,'DisplayName','Mode Boundary');
end
% FDR/FAR labels for T_phi^2
ylims = ylim;
y_text_phi = ylims(2) * 0.7;
for k = 1:3
    seg_start = 1;
    if k > 1
        seg_start = offsets(k-1) + 1;
    end
    seg_end = offsets(k);
    label = sprintf('FDR=%.2f%%, FAR=%.2f%%', FDR_phi_vals(k)*100, FAR_phi_vals(k)*100);
    x_pos = (seg_start + seg_end) / 2;
    text(x_pos, y_text_phi, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', 14, 'Color', [0.2 0.2 0.2], 'FontWeight', 'bold');
end
ylabel('$T_{\phi}^2$', 'Interpreter', 'latex');
xlim([1, offsets(end)]);
grid off;
% Add title with average FDR/FAR for T_phi
avg_FDR_phi = mean(FDR_phi_vals) * 100;
avg_FAR_phi = mean(FAR_phi_vals) * 100;
title(sprintf('$T_{\\phi}^2$ (Avg FDR=%.2f%%, Avg FAR=%.2f%%)', avg_FDR_phi, avg_FAR_phi), 'Interpreter', 'latex');

% Bottom: T_c^2
subplot(2, 1, 2);
p11=plot(xs, T_c_all, 'LineWidth', 3, 'Color', color_line,'DisplayName','Statistics'); hold on;
set(gca, 'YScale', 'log');
p22=plot([1, offsets(1)], [CL_T_c(1), CL_T_c(1)], '--', 'LineWidth', 3, 'Color', color_limit,'DisplayName','Statistics');
plot([offsets(1)+1, offsets(2)], [CL_T_c(2), CL_T_c(2)], '--', 'LineWidth', 3, 'Color', color_limit);
plot([offsets(2)+1, offsets(3)], [CL_T_c(3), CL_T_c(3)], '--', 'LineWidth', 3, 'Color', color_limit);
ylims = ylim;
for i = 1:3
    fs = fault_global(i, 1); fe = fault_global(i, 2);
    p33 = patch([fs, fe, fe, fs], [ylims(1), ylims(1), ylims(2), ylims(2)], ...
              color_fault, 'FaceAlpha', 0.2, 'EdgeColor', 'none','DisplayName','Fault Zone');
    uistack(p33, 'bottom');
end
for i = 1:numel(offsets)-1
    p44=xline(offsets(i), '--', 'LineWidth', 5, 'Color', color_boundary,'DisplayName','Mode Boundary');
end
% FDR/FAR labels for T_c^2
ylims = ylim;
y_text_c = ylims(2) * 0.7;
for k = 1:3
    seg_start = 1;
    if k > 1
        seg_start = offsets(k-1) + 1;
    end
    seg_end = offsets(k);
    label = sprintf('FDR=%.2f%%, FAR=%.2f%%', FDR_c_vals(k)*100, FAR_c_vals(k)*100);
    x_pos = (seg_start + seg_end) / 2;
    text(x_pos, y_text_c, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', 14, 'Color', [0.2 0.2 0.2], 'FontWeight', 'bold');
end
xlabel('Samples');
ylabel('$T_c^2$', 'Interpreter', 'latex');
xlim([1, offsets(end)]);
grid off;
% Add title with average FDR/FAR for T_c
avg_FDR_c = mean(FDR_c_vals) * 100;
avg_FAR_c = mean(FAR_c_vals) * 100;
title(sprintf('$T_c^2$ (Avg FDR=%.2f%%, Avg FAR=%.2f%%)', avg_FDR_c, avg_FAR_c), 'Interpreter', 'latex');
legend([p11 p22 p33 p44]);

% Save combined
saveas(fig3, fullfile(out_dir, 'cuihua_combined_styled.fig'));
saveas(fig3, fullfile(out_dir, 'cuihua_combined_styled.png'));
fprintf('Saved: %s\n', fullfile(out_dir, 'cuihua_combined_styled.png'));

fprintf('\n=== All plots saved to: %s ===\n', out_dir);

%% ========== Helper Function ==========
function [fdr, far] = calc_fdr_far(alarm, fault_range, s)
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
