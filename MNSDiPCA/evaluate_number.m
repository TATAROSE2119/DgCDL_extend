%% Evaluate Number dataset (5 modes, concatenated monitoring plot)
% Test data:
%   number_data/mode{i}_test_normal.mat (500 samples each)
%   number_data/mode{i}_test_fault.mat (500 samples each)
%
% Test sequence per mode: normal(500) + fault(500) = 1000 samples
% Total test samples: 5 * 1000 = 5000 samples
% Fault range per mode (local): [501, 1000]
% Mode boundary: every 1000 samples

if ~exist('Model_5', 'var')
    error('evaluate_number: run main_number first to get Model_5.');
end

num_modes = 5;
samples_per_mode = 1000;
fault_start_local = 501;  % fault starts at sample 501 within each mode
fault_end_local = 1000;   % fault ends at sample 1000 within each mode

% Load training data for per-mode control limits
X_train = cell(num_modes, 1);
for i = 1:num_modes
    X_train{i} = load_cuihua_data(fullfile('number_data', sprintf('mode%d_train.mat', i)), 'train_data');
end

% Load and concatenate test data (normal + fault per mode)
X_test_all = cell(num_modes, 1);
for i = 1:num_modes
    X_normal = load_cuihua_data(fullfile('number_data', sprintf('mode%d_test_normal.mat', i)), 'test_normal_data');
    X_fault = load_cuihua_data(fullfile('number_data', sprintf('mode%d_test_fault.mat', i)), 'test_fault_data');
    X_test_all{i} = [X_normal; X_fault];  % normal + fault concatenation
end

% Compute mode indices (global)
mode_indices = zeros(num_modes, 2);
for i = 1:num_modes
    mode_indices(i, 1) = (i - 1) * samples_per_mode + 1;
    mode_indices(i, 2) = i * samples_per_mode;
end

% Per-mode control limits from normal training data
Stats_modes = cell(num_modes, 1);
for i = 1:num_modes
    Stats_modes{i} = Compute_Mode_Stats(Model_5, X_train{i}, 0.99);
end

% Online monitoring per mode
Res_modes = cell(num_modes, 1);
alarm_modes = cell(num_modes, 1);
alarm_phi_modes = cell(num_modes, 1);  % T_phi^2 only
alarm_c_modes = cell(num_modes, 1);    % T_c^2 only
for i = 1:num_modes
    Res_modes{i} = Online_Monitoring(X_test_all{i}, Model_5, Stats_modes{i});
    alarm_phi_modes{i} = Res_modes{i}.T_phi > Stats_modes{i}.Thresh_T_phi;
    alarm_c_modes{i} = Res_modes{i}.T_c > Stats_modes{i}.Thresh_T_c;
    alarm_modes{i} = alarm_phi_modes{i} | alarm_c_modes{i};
end

% Concatenate for plotting
T_phi_all = [];
T_c_all = [];
for i = 1:num_modes
    T_phi_all = [T_phi_all; Res_modes{i}.T_phi];
    T_c_all = [T_c_all; Res_modes{i}.T_c];
end
Res.T_phi = T_phi_all;
Res.T_c = T_c_all;

s_local = Model_5.s;

% Per-mode FDR/FAR (combined)
FDR = zeros(num_modes, 1);
FAR = zeros(num_modes, 1);
fault_range_local = [fault_start_local, fault_end_local];

for i = 1:num_modes
    [FDR(i), FAR(i)] = calc_fdr_far_local(alarm_modes{i}, fault_range_local, s_local);
end

% Per-mode FDR/FAR for T_phi^2 only
FDR_phi = zeros(num_modes, 1);
FAR_phi = zeros(num_modes, 1);
for i = 1:num_modes
    [FDR_phi(i), FAR_phi(i)] = calc_fdr_far_local(alarm_phi_modes{i}, fault_range_local, s_local);
end

% Per-mode FDR/FAR for T_c^2 only
FDR_c = zeros(num_modes, 1);
FAR_c = zeros(num_modes, 1);
for i = 1:num_modes
    [FDR_c(i), FAR_c(i)] = calc_fdr_far_local(alarm_c_modes{i}, fault_range_local, s_local);
end

% Report table
mode_names = cell(num_modes, 1);
for i = 1:num_modes
    mode_names{i} = sprintf('Mode%d', i);
end
T = table(mode_names, FDR, FAR, 'VariableNames', {'mode', 'FDR', 'FAR'});
disp('=== Number Dataset FDR/FAR per mode (alarm = T_phi^2 OR T_c^2) ===');
disp(T);

% Average FDR/FAR
fprintf('Average FDR: %.4f, Average FAR: %.4f\n', mean(FDR), mean(FAR));

% Save results to CSV
FDR_percent = FDR;
FAR_percent = FAR;
T_out = table(mode_names, FDR_percent, FAR_percent, ...
    'VariableNames', {'mode', 'FDR_percent', 'FAR_percent'});
out_path = fullfile(pwd, 'number_FDR_FAR.csv');
writetable(T_out, out_path);
fprintf('Saved CSV: %s\n', out_path);

%% ========== Handle zeros for log scale ==========
T_phi_all = Res.T_phi(:);
T_c_all = Res.T_c(:);
T_phi_all(T_phi_all == 0) = NaN;
T_c_all(T_c_all == 0) = NaN;

%% ========== Compute fault ranges in global indices ==========
fault_global = zeros(num_modes, 2);
for i = 1:num_modes
    fault_global(i, 1) = mode_indices(i, 1) + fault_start_local - 1;  % 501 in each mode
    fault_global(i, 2) = mode_indices(i, 2);  % 1000 in each mode
end

%% ========== Global Plot Settings ==========
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontSize', 18);

% Color scheme
color_line = '#390099';       % Deep purple for statistics line
color_limit = '#FF0054';      % Red for control limit
color_fault = [255 84 0]/255; % Orange for fault zone
color_boundary = '#FFBD00';   % Yellow for mode boundary

%% ========== Create Output Directory ==========
out_dir = fullfile(pwd, 'number_plots');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

%% ========== Extract control limits ==========
CL_T_phi = zeros(num_modes, 1);
CL_T_c = zeros(num_modes, 1);
for i = 1:num_modes
    CL_T_phi(i) = Stats_modes{i}.Thresh_T_phi;
    CL_T_c(i) = Stats_modes{i}.Thresh_T_c;
end

%% ========== Mode boundaries (global indices) ==========
offsets = mode_indices(:, 2);  % [1000, 2000, 3000, 4000, 5000]

%% ========== Combined Figure (Subplots) ==========
fprintf('\nGenerating combined monitoring plot...\n');
fig = figure('Name', 'Number Dataset Combined Monitoring', 'Position', [0 100 1800 700]);
xs = 1:numel(T_phi_all);

% Top: T_phi^2
subplot(2, 1, 1);
p0 = plot(xs, T_phi_all, 'LineWidth', 3, 'Color', color_line, 'DisplayName', 'Statistics');
hold on;
set(gca, 'YScale', 'log');

% Per-mode control limits
for i = 1:num_modes
    if i == 1
        p1 = plot([mode_indices(i, 1), mode_indices(i, 2)], [CL_T_phi(i), CL_T_phi(i)], ...
                  '--', 'LineWidth', 3, 'Color', color_limit, 'DisplayName', 'Control Limit');
    else
        plot([mode_indices(i, 1), mode_indices(i, 2)], [CL_T_phi(i), CL_T_phi(i)], ...
             '--', 'LineWidth', 3, 'Color', color_limit);
    end
end

% Shade fault zones
ylims = ylim;
for i = 1:num_modes
    fs = fault_global(i, 1);
    fe = fault_global(i, 2);
    p2 = patch([fs, fe, fe, fs], [ylims(1), ylims(1), ylims(2), ylims(2)], ...
              color_fault, 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
    uistack(p2, 'bottom');
end

% Mode boundaries
for i = 1:num_modes-1
    p3 = xline(offsets(i), '--', 'LineWidth', 5, 'Color', color_boundary, 'DisplayName', 'Mode Boundary');
end

title(sprintf('FDR=%.2f%%, FAR=%.2f%%', mean(FDR_phi)*100, mean(FAR_phi)*100), ...
      'Interpreter', 'latex', 'FontSize', 18,'FontName','Times New Roman','FontWeight','bold');
ylabel('T_{\phi}^2', 'Interpreter', 'tex');
xlim([1, offsets(end)]);
grid off;

% Bottom: T_c^2
subplot(2, 1, 2);
p11 = plot(xs, T_c_all, 'LineWidth', 3, 'Color', color_line, 'DisplayName', 'Statistics');
hold on;
set(gca, 'YScale', 'log');

% Per-mode control limits
for i = 1:num_modes
    if i == 1
        p22 = plot([mode_indices(i, 1), mode_indices(i, 2)], [CL_T_c(i), CL_T_c(i)], ...
                   '--', 'LineWidth', 3, 'Color', color_limit, 'DisplayName', 'Control Limit');
    else
        plot([mode_indices(i, 1), mode_indices(i, 2)], [CL_T_c(i), CL_T_c(i)], ...
             '--', 'LineWidth', 3, 'Color', color_limit);
    end
end

% Shade fault zones
ylims = ylim;
for i = 1:num_modes
    fs = fault_global(i, 1);
    fe = fault_global(i, 2);
    p33 = patch([fs, fe, fe, fs], [ylims(1), ylims(1), ylims(2), ylims(2)], ...
               color_fault, 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
    uistack(p33, 'bottom');
end

% Mode boundaries
for i = 1:num_modes-1
    p44 = xline(offsets(i), '--', 'LineWidth', 5, 'Color', color_boundary, 'DisplayName', 'Mode Boundary');
end

title(sprintf('FDR=%.2f%%, FAR=%.2f%%', mean(FDR_c)*100, mean(FAR_c)*100), ...
      'Interpreter', 'latex', 'FontSize', 18,'FontName','Times New Roman','FontWeight','bold');
xlabel('Samples');
ylabel('T_c^2', 'Interpreter', 'tex');
xlim([1, offsets(end)]);
grid off;
legend([p11 p22 p33 p44]);

% Save combined
savefig(fig, fullfile(out_dir, 'number_combined_styled.fig'));
saveas(fig, fullfile(out_dir, 'number_combined_styled.png'));
fprintf('Saved: %s\n', fullfile(out_dir, 'number_combined_styled.png'));

fprintf('\n=== All plots saved to: %s ===\n', out_dir);

%% ---- local helpers ----
function [fdr, far] = calc_fdr_far_local(alarm, fault_range, s)
    % fault_range: [start, end] in mode-local indices (1-based)
    fault_idx = fault_range(1):fault_range(2);
    normal_idx = 1:fault_range(1)-1;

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
