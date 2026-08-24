% EVALUATE_FAULTS
% 使用已训练好的 MNSDIPCA 模型，对 21 个故障在三个 mode 下的
% 拼接测试数据进行监测，分别计算：
%   - 动态指标 T_phi^2 的 FDR / FAR
%   - 静态指标 T_c^2 的 FDR / FAR
%   - 论文定义的“总报警”(T_phi^2 OR T_c^2) 的最终 FDR / FAR
% 并生成对应的监测图与结果表格。
%
% 使用方法：
%   1) 先运行 main，得到 Model_3, Stats_3
%   2) 在同一工作空间中运行：
%          evaluate_faults

if ~exist('Model_3', 'var') || ~exist('Stats_3', 'var')
    error('evaluate_faults: 请先运行 main 以获得 Model_3 和 Stats_3。');
end

num_faults     = 21;
num_modes      = 3;
seg_len_normal = 200;
seg_len_fault  = 1000;

Eval_Model = Model_3;
Eval_Stats = Stats_3;

plot_dir = fullfile(pwd, 'fault_plots');
if ~exist(plot_dir, 'dir')
    mkdir(plot_dir);
end

% Global figure style (match monitoring plot style)
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontSize', 18);

% 分别统计动态指标 T_phi 和静态指标 T_c 的 FDR / FAR
FDR_phi = zeros(num_faults, num_modes);
FAR_phi = zeros(num_faults, num_modes);
FDR_c   = zeros(num_faults, num_modes);
FAR_c   = zeros(num_faults, num_modes);

% 按论文定义（T_phi^2 或 T_c^2 任一超限即报警）的总体 FDR / FAR
FDR_all = zeros(num_faults, num_modes);
FAR_all = zeros(num_faults, num_modes);

for f = 1:num_faults
    % 构造当前故障的拼接测试序列
    [X_seq, seg_info] = build_fault_test_sequence(f, seg_len_normal, seg_len_fault);

    % 在线监测
    Res = Online_Monitoring(X_seq, Eval_Model, Eval_Stats); % 由模型的 mu_x / sigma_x 统一标准化
    alarm_phi = (Res.T_phi > Eval_Stats.Thresh_T_phi);
    alarm_c   = (Res.T_c   > Eval_Stats.Thresh_T_c);
    alarm_all = alarm_phi | alarm_c;  % 论文中的报警定义

    s_local = Eval_Model.s;
    N_total = numel(alarm_phi);

    % 逐 mode 计算 FAR / FDR
    for m_id = 1:num_modes
        % 正常段：该 mode 的 normal 部分
        idx_norm_seg = find(seg_info.mode_id == m_id & ~seg_info.is_fault);
        if ~isempty(idx_norm_seg)
            idx_range = seg_info.start_idx(idx_norm_seg):seg_info.end_idx(idx_norm_seg);
            idx_range = idx_range(idx_range > s_local & idx_range <= N_total);
            if ~isempty(idx_range)
                FAR_phi(f, m_id) = mean(alarm_phi(idx_range));
                FAR_c(f,   m_id) = mean(alarm_c(idx_range));
                FAR_all(f, m_id) = mean(alarm_all(idx_range));
            else
                FAR_phi(f, m_id) = NaN;
                FAR_c(f,   m_id) = NaN;
                FAR_all(f, m_id) = NaN;
            end
        else
            FAR_phi(f, m_id) = NaN;
            FAR_c(f,   m_id) = NaN;
            FAR_all(f, m_id) = NaN;
        end

        % 故障段：该 mode 的 fault 部分
        idx_fault_seg = find(seg_info.mode_id == m_id & seg_info.is_fault);
        if ~isempty(idx_fault_seg)
            idx_range = seg_info.start_idx(idx_fault_seg):seg_info.end_idx(idx_fault_seg);
            idx_range = idx_range(idx_range > s_local & idx_range <= N_total);
            if ~isempty(idx_range)
                FDR_phi(f, m_id) = mean(alarm_phi(idx_range));
                FDR_c(f,   m_id) = mean(alarm_c(idx_range));
                FDR_all(f, m_id) = mean(alarm_all(idx_range));
            else
                FDR_phi(f, m_id) = NaN;
                FDR_c(f,   m_id) = NaN;
                FDR_all(f, m_id) = NaN;
            end
        else
            FDR_phi(f, m_id) = NaN;
            FDR_c(f,   m_id) = NaN;
            FDR_all(f, m_id) = NaN;
        end
    end

    % 监测图：每个故障一张图
    plot_opts = struct();
    plot_opts.fdr_phi = FDR_phi(f, :);
    plot_opts.far_phi = FAR_phi(f, :);
    plot_opts.fdr_c   = FDR_c(f, :);
    plot_opts.far_c   = FAR_c(f, :);
    plot_opts.mode_labels = {'M1','M2','M3'};
    fig = plot_fault_monitoring(f, seg_info, Res, Eval_Stats, plot_opts);
    save_path_png = fullfile(plot_dir, sprintf('fault_%02d.png', f));
    save_path_fig = fullfile(plot_dir, sprintf('fault_%02d.fig', f));
    saveas(fig, save_path_png);
    saveas(fig, save_path_fig);
    close(fig);
end

% ==== 结果汇总为表格 ====
fault_ids = (1:num_faults).';
row_names = compose('F%d', fault_ids);

T_phi_table = table( ...
    FDR_phi(:,1), FDR_phi(:,2), FDR_phi(:,3), ...
    FAR_phi(:,1), FAR_phi(:,2), FAR_phi(:,3), ...
    'VariableNames', {'FDR_M1','FDR_M2','FDR_M3','FAR_M1','FAR_M2','FAR_M3'}, ...
    'RowNames', row_names);

T_c_table = table( ...
    FDR_c(:,1), FDR_c(:,2), FDR_c(:,3), ...
    FAR_c(:,1), FAR_c(:,2), FAR_c(:,3), ...
    'VariableNames', {'FDR_M1','FDR_M2','FDR_M3','FAR_M1','FAR_M2','FAR_M3'}, ...
    'RowNames', row_names);

T_all_table = table( ...
    FDR_all(:,1), FDR_all(:,2), FDR_all(:,3), ...
    FAR_all(:,1), FAR_all(:,2), FAR_all(:,3), ...
    'VariableNames', {'FDR_M1','FDR_M2','FDR_M3','FAR_M1','FAR_M2','FAR_M3'}, ...
    'RowNames', row_names);

disp('=== T_{\varphi}^2 statistics (dynamic, per-index) ===');
disp(T_phi_table);

disp('=== T_c^2 statistics (static, per-index) ===');
disp(T_c_table);

disp('=== Overall FDR/FAR (alarm = T_{\varphi}^2 OR T_c^2) ===');
disp(T_all_table);

% ==== 导出最终 overall FDR/FAR 到 CSV ====
% 格式：fault_id, mode, FDR, FAR（百分比字符串，如 99.88%）
csv_fault_id = {};
csv_mode     = {};
csv_FDR      = {};
csv_FAR      = {};

mode_labels = {'M1','M2','M3'};

for f = 1:num_faults
    for m_id = 1:num_modes
        csv_fault_id{end+1,1} = f; %#ok<AGROW>
        csv_mode{end+1,1}     = mode_labels{m_id}; %#ok<AGROW>

        fdr_val = FDR_all(f, m_id);
        far_val = FAR_all(f, m_id);

        if isnan(fdr_val)
            csv_FDR{end+1,1} = '';
        else
            csv_FDR{end+1,1} = sprintf('%.2f%%', fdr_val * 100);
        end

        if isnan(far_val)
            csv_FAR{end+1,1} = '';
        else
            csv_FAR{end+1,1} = sprintf('%.2f%%', far_val * 100);
        end
    end
end

csv_table = table(csv_fault_id, csv_mode, csv_FDR, csv_FAR, ...
    'VariableNames', {'fault_id','mode','FDR','FAR'});

output_csv = 'overall_FDR_FAR.csv';
writetable(csv_table, output_csv);
fprintf('Overall FDR/FAR table written to %s\n', output_csv);
