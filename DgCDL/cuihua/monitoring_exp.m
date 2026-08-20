 %% ========== 1. 加载最终融合字典 ==========
%load('最终融合字典.mat', 'Dictionary_history'); % 假定你有这个文件
load("Dlast_cuihua_SVD.mat");
D_K = Dlast;                 % [8, n_atoms]
sparsity = 3; 

%% ========== 2. 拼接1~5 mode训练/测试数据 ==========
Y_train = [];
Y_test = [];

load("data_selected_F1.mat");Y_train=[Y_train;data_selected];
load("data_selected_F2.mat");Y_train=[Y_train;data_selected];
load("data_selected_F3.mat");Y_train=[Y_train;data_selected];
%load("data_selected_F4.mat");Y_train=[Y_train;data_selected];

load("test_data_F1.mat");Y_test=[Y_test;test_data];
load("test_data_F2.mat");Y_test=[Y_test;test_data];
load("test_data_F3.mat");Y_test=[Y_test;test_data];
%load("test_data_F4.mat");Y_test=[Y_test;test_data];

Y_train = Y_train';          % [特征, 总样本数]
Y_test = Y_test';

Y_train=cell2mat(Y_train);
Y_test=cell2mat(Y_test);

%% ========== 3. 训练数据：OMP编码+R统计量 ==========
R_train = zeros(1, size(Y_train,2));
for i = 1:size(Y_train,2)
    y = Y_train(:,i);
    x = omp(D_K, y, sparsity);
    R_train(i) = norm(y - D_K*x, 2)^2;
end

    % 使用KDE估计统计量的分布并计算控制限
    [f_R, xi_R] = ksdensity(R_train,  'Function', 'cdf');
    % 找到 1-alpha 分位数
    idx_R = find(f_R >= 1 - 0.01, 1, 'first');
    R_limit= xi_R(idx_R);
%% ========== 4. 测试集：OMP编码+R统计量 =========

R_test = zeros(1, size(Y_test,2));
for i = 1:size(Y_test,2)
    y = Y_test(:,i);
    x = omp(D_K, y, sparsity);
    R_test(i) = norm(y - D_K*x, 2)^2;
end


%% ========== 6. 计算FAR/FDR ==========
n_test = size(Y_test,2);
n_mode = 3;
n_normal_each = 500; % 假设每个test_normal_data样本数一致
n_fault_each = 500;   % 假设每个test_fault_data样本数一致
n_normal = n_mode * n_normal_each;
n_fault  = n_mode * n_fault_each;

R_test_normal = R_test(1:n_normal);
R_test_fault  = R_test(n_normal+1 : n_normal+n_fault);

FAR = sum(R_test_normal > R_limit) / n_normal;
FDR = sum(R_test_fault  > R_limit) / n_fault;
fprintf('FAR=%.3f, FDR=%.3f\n', FAR, FDR);

%% ========== 6. 计算 Precision（可同时保留 FAR/FDR） ==========
n_test  = size(Y_test,2);
n_mode  = 3;            % 数据中包含的工况数量
n_normal_each = 500;    % 每种工况的正常样本数
n_fault_each  = 501;    % 每种工况的故障样本数

% —— 1) 构造标签（0 = 正常，1 = 故障） ——
n_normal = n_mode * n_normal_each;
n_fault  = n_mode * n_fault_each;
n_total_expected = n_normal + n_fault;

% 检查实际测试数据大小
fprintf('实际测试样本数: %d, 期望样本数: %d\n', n_test, n_total_expected);

% 根据实际数据大小构造标签
if n_test == n_total_expected
    labels = [zeros(1,n_normal), ones(1,n_fault)];   % 1×n_test
else
    % 如果数据大小不匹配，按比例分配
    labels = [zeros(1,floor(n_test/2)), ones(1,n_test-floor(n_test/2))];
    fprintf('警告: 数据大小不匹配，按比例分配标签\n');
end

% ---- 2) 根据控制限得到模型预测 ----
pred = (R_test > R_limit);   % 1×n_test 或 n_test×1

% ---- 3) 确保pred和labels大小一致 ----
pred = pred(:);              % 统一成列向量
labels = labels(:);          % 统一成列向量

% 确保两个向量长度相同
min_length = min(length(pred), length(labels));
pred = pred(1:min_length);
labels = labels(1:min_length);

fprintf('pred大小: %s, labels大小: %s\n', mat2str(size(pred)), mat2str(size(labels)));

% ---- 4) 统计混淆矩阵要素 ----
TP = sum(pred  &  labels);   % 报警且真实为故障
FP = sum(pred  & ~labels);   % 报警但真实正常
FN = sum(~pred &  labels);   % 未报但真实故障
TN = sum(~pred & ~labels);   % 未报且真实正常

% —— 5) 评价指标 ——
Precision = TP / max(TP + FP, eps);  % 加 eps 防零
Recall    = TP / max(TP + FN, eps);  % 可选：事件检测率
F1_score  = 2 * Precision * Recall / max(Precision + Recall, eps); % 可选：综合指标

% —— 5) 若仍需 FAR / FDR，可保留 —— 
FAR = FP / n_normal;             % 误报率（对正常样本而言）
FDR = FN / n_fault;              % 漏检率（对故障样本而言）

fprintf('Precision = %.3f | Recall = %.3f | F1 = %.3f\n', Precision, Recall, F1_score);
fprintf('FAR = %.3f | FDR = %.3f\n', FAR, FDR);
%% ========== 5. 画统计量与控制限 ==========
% 定义故障范围（每个模式的故障起止位置，相对于该段起始）
fault_ranges = [790 919; 925 941; 713 766];

% 根据实际测试数据计算每段长度
n_total_test = numel(R_test);
seg_len = [n_total_test / n_mode, n_total_test / n_mode, n_total_test / n_mode];
% 如果不能整除，使用实际的分段
if mod(n_total_test, n_mode) ~= 0
    % 假设每段长度相同，取整
    single_seg_len = floor(n_total_test / n_mode);
    seg_len = repmat(single_seg_len, 1, n_mode);
    seg_len(end) = n_total_test - sum(seg_len(1:end-1)); % 最后一段取剩余
end
offsets = cumsum(seg_len);
n_datasets = n_mode;

% 计算每段的FAR和FDR（基于实际故障区间）
FAR_stat = zeros(1, n_datasets);
FDR_stat = zeros(1, n_datasets);
for i = 1:n_datasets
    seg_start = 1;
    if i > 1
        seg_start = offsets(i-1) + 1;
    end
    seg_end = offsets(i);

    % 该段的故障区间（相对于段起始）
    fs = fault_ranges(i, 1);
    fe = fault_ranges(i, 2);

    % 获取该段的R值
    R_seg = R_test(seg_start:min(seg_end, numel(R_test)));

    % 正常样本索引（不在故障区间内）
    normal_idx = setdiff(1:numel(R_seg), fs:fe);
    % 故障样本索引
    fault_idx = fs:min(fe, numel(R_seg));

    R_seg_normal = R_seg(normal_idx);
    R_seg_fault = R_seg(fault_idx);

    if ~isempty(R_seg_normal)
        FAR_stat(i) = sum(R_seg_normal > R_limit) / numel(R_seg_normal);
    end
    if ~isempty(R_seg_fault)
        FDR_stat(i) = sum(R_seg_fault > R_limit) / numel(R_seg_fault);
    end
end

fprintf('每段FAR: %.4f, %.4f, %.4f\n', FAR_stat(1), FAR_stat(2), FAR_stat(3));
fprintf('每段FDR: %.4f, %.4f, %.4f\n', FDR_stat(1), FDR_stat(2), FDR_stat(3));

fig_monitor_only = figure('Name', 'DMCDL Cuihua Monitoring (Only)', 'Position', [0 100 1800 700]);
ax_only = axes(fig_monitor_only);
xs = 1:numel(R_test);
p1o = plot(xs, R_test, 'LineWidth', 3, 'DisplayName', 'Statistics ', 'Color', '#390099');
hold on;
set(gca, 'YScale', 'log');

p2o = yline(R_limit, '--', 'LineWidth', 3, 'DisplayName', 'Control Limit', 'Color', '#FF0054');

ylims = ylim;
p3o = [];
for i = 1:n_datasets
    if size(fault_ranges, 1) < i
        continue;
    end
    offset = 0;
    if i > 1
        offset = offsets(i - 1);
    end
    fs = fault_ranges(i, 1);
    fe = fault_ranges(i, 2);
    if isfinite(fs) && isfinite(fe) && fs > 0 && fe >= fs
        fs = max(1, min(fs, seg_len(i)));
        fe = max(fs, min(fe, seg_len(i)));
        p3o = patch([offset + fs, offset + fe, offset + fe, offset + fs], ...
                    [ylims(1), ylims(1), ylims(2), ylims(2)], ...
                    [255 84 0] / 255, 'FaceAlpha', 0.2, 'EdgeColor', 'none', ...
                    'DisplayName', 'Fault Zone');
        if exist('uistack', 'file') == 2
            uistack(p3o, 'bottom');
        end
    end
end

p4o = [];
for i = 1:numel(offsets) - 1
    p4o = xline(offsets(i), 'k--', 'LineWidth', 5, 'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
end

xlabel('Samples');
ylabel('R');
xlim([1 numel(R_test)]);
grid off;
set(gca, 'FontSize', 14, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

handles = p1o;
if ~isempty(p2o), handles(end+1) = p2o; end
if exist('p3o', 'var') && ~isempty(p3o), handles(end+1) = p3o; end
if ~isempty(p4o), handles(end+1) = p4o; end
legend(handles, 'Location','best');

ylims = ylim;
y_text = ylims(2) - 0.02 * (ylims(2) - ylims(1));
for k = 1:numel(offsets)
    seg_start = 1;
    if k > 1
        seg_start = offsets(k - 1) + 1;
    end
    seg_end = offsets(k);
    if numel(FDR_stat) >= k && numel(FAR_stat) >= k && isfinite(FDR_stat(k)) && isfinite(FAR_stat(k))
        label = sprintf('FDR=%.2f%% , FAR=%.2f%%', FDR_stat(k) * 100, FAR_stat(k) * 100);
        x_pos = (seg_start + seg_end) / 2;
        text(x_pos, y_text, label, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
            'FontSize', 16, 'Color', [0.2 0.2 0.2], 'Interpreter', 'none', 'FontWeight', 'bold');
    end
end

title(['Precision = ' num2str(Precision*100,'%.2f') '%']);

%% ========== 7. 保存监测结果 ==========
fprintf('\n7. 保存监测结果...\n');

dmcdl_cuihua_monitoring_results = struct();
dmcdl_cuihua_monitoring_results.method = 'DMCDL_Cuihua';
dmcdl_cuihua_monitoring_results.dictionary_size = size(D_K);
dmcdl_cuihua_monitoring_results.sparsity = sparsity;
dmcdl_cuihua_monitoring_results.R_limit = R_limit;
dmcdl_cuihua_monitoring_results.R_train = R_train;
dmcdl_cuihua_monitoring_results.R_test = R_test;
dmcdl_cuihua_monitoring_results.FAR_stat = FAR_stat;
dmcdl_cuihua_monitoring_results.FDR_stat = FDR_stat;
dmcdl_cuihua_monitoring_results.FAR = FAR;
dmcdl_cuihua_monitoring_results.FDR = FDR;
dmcdl_cuihua_monitoring_results.Precision = Precision;
dmcdl_cuihua_monitoring_results.Recall = Recall;
dmcdl_cuihua_monitoring_results.F1_score = F1_score;

save('DgCDL_cuihua_monitoring_results.mat', 'DgCDL_cuihua_monitoring_results');

if exist('fig_monitor_only', 'var') && isgraphics(fig_monitor_only)
    out_dir = fullfile(pwd, 'figs');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end
    saveas(fig_monitor_only, fullfile(out_dir, 'dmcdl_cuihua_monitoring_only.fig'));
    saveas(fig_monitor_only, fullfile(out_dir, 'dmcdl_cuihua_monitoring_only.png'));
    fprintf('   Saved standalone monitoring figure to: %s\n', out_dir);
end

fprintf('   监测结果已保存到: dmcdl_cuihua_monitoring_results.mat\n');
