%% MNSDIPCA 主程序 (Main Script)
% 对应论文：Section IV - Case Studies (TE Process Mode 1, 2, 3)
% 目标：依次学习 Mode 1, Mode 2, Mode 3，并测试持续学习能力
%
% 说明：
% 1) 由于无法直接访问论文的全部公式，这里严格按照你给出的伪代码
%    将各个步骤补全为可运行的 MATLAB 代码。
% 2) Algorithm_1_ADMM 中真正的 ADMM 更新依赖论文的具体推导，
%    这里采用“非线性映射 + PCA + VAR”的简化实现，接口保持一致，
%    方便你之后替换为论文中的精确 ADMM 版本。
% 3) TE 数据的训练 / 测试划分方式在论文中未完全给出，这里采用
%    “按文件顺序 70% 用于训练，30% 用于测试”的默认策略，你可以
%    根据论文实际设定在 load_TE_data 中修改。

clc; clear; close all;

% 全局参数设置
s = 2;              % 自回归阶数 (Autoregressive order)
l = 3;              % 动态潜变量个数 (Number of latent variables)
lambda1 = 0.1;      % 稀疏正则化系数 (Eq. 7) — 简化实现中仅作占位
rho_w = 10;         % ADMM 惩罚参数 for w   — 简化实现中未实际使用
rho_beta = 10;      % ADMM 惩罚参数 for beta — 简化实现中未实际使用
alpha_sim = 0.9;    % 余弦相似度阈值 (Section III-A)

% 记忆库：用于存储历史模式的代表性数据
Memory_Buffer = {}; 

%% === 阶段 K=1: 学习 Mode 1 ===
fprintf('Start Learning Mode 1...\n');
% 1. 获取数据
[X1_train, X1_test] = load_TE_data(1); 
Mu_Mode{1} = mean(X1_train, 1);
Sigma_Mode{1} = std(X1_train, 0, 1);
Sigma_Mode{1}(Sigma_Mode{1} < 1e-6) = 1;

% 2. 准备训练数据 (Mode 1 没有历史数据)
X_current_raw = X1_train;
X_history_raw = []; % 空
[Model_1, Stats_1] = Train_MNSDIPCA(X_current_raw, X_history_raw, s, l, lambda1, rho_w, rho_beta);

% 3. 更新记忆库：这里直接存完整训练数据，避免回放样本过少导致阈值失真
Memory_Buffer{1} = X1_train;

% 4. 在线监测测试 (Algorithm 3)
Results_1 = Online_Monitoring(X1_test, Model_1, Stats_1);

%% === 阶段 K=2: 学习 Mode 2 (持续学习) ===
fprintf('Start Learning Mode 2 (with Replay)...\n');
% 1. 获取数据
[X2_train, X2_test] = load_TE_data(2);
Mu_Mode{2} = mean(X2_train, 1);
Sigma_Mode{2} = std(X2_train, 0, 1);
Sigma_Mode{2}(Sigma_Mode{2} < 1e-6) = 1;

% 2. 准备训练数据 (混合 Mode 2 和 Mode 1 的代表性数据)
X_current_raw = X2_train;
X_history_raw = Memory_Buffer{1}; % 回放 Mode 1
[Model_2, Stats_2] = Train_MNSDIPCA(X_current_raw, X_history_raw, s, l, lambda1, rho_w, rho_beta);

% 3. 更新记忆库：存完整训练数据
Memory_Buffer{2} = X2_train;

% 4. 测试 (Model 2 应该能同时监测 Mode 1 和 Mode 2)
Results_2_on_Mode2 = Online_Monitoring(X2_test, Model_2, Stats_2);
Results_2_on_Mode1 = Online_Monitoring(X1_test, Model_2, Stats_2); % 验证防遗忘

%% === 阶段 K=3: 学习 Mode 3 (持续学习) ===
fprintf('Start Learning Mode 3 (with Replay)...\n');
% 1. 获取数据
[X3_train, X3_test] = load_TE_data(3);
Mu_Mode{3} = mean(X3_train, 1);
Sigma_Mode{3} = std(X3_train, 0, 1);
Sigma_Mode{3}(Sigma_Mode{3} < 1e-6) = 1;

% 2. 准备训练数据 (混合 Mode 3 和 Memory{1}, Memory{2})
X_current_raw = X3_train;
if ~isempty(Memory_Buffer)
    X_history_raw = [];
    if numel(Memory_Buffer) >= 1 && ~isempty(Memory_Buffer{1})
        X_history_raw = [X_history_raw; Memory_Buffer{1}];
    end
    if numel(Memory_Buffer) >= 2 && ~isempty(Memory_Buffer{2})
        X_history_raw = [X_history_raw; Memory_Buffer{2}];
    end
else
    X_history_raw = [];
end
[Model_3, Stats_3] = Train_MNSDIPCA(X_current_raw, X_history_raw, s, l, lambda1, rho_w, rho_beta);

% 3. 更新记忆库：存完整训练数据
Memory_Buffer{3} = X3_train;

% 4. 测试 (Model 3 应该能同时监测 Mode 1, Mode 2 和 Mode 3)
Results_3_on_Mode3 = Online_Monitoring(X3_test, Model_3, Stats_3);
Results_3_on_Mode2 = Online_Monitoring(X2_test, Model_3, Stats_3);
Results_3_on_Mode1 = Online_Monitoring(X1_test, Model_3, Stats_3);

fprintf('All training stages (Mode 1–3) finished.\n');

% 保存每个 mode 的均值/方差，供评估阶段使用
Model_3.mu_x_mode = Mu_Mode;
Model_3.sigma_x_mode = Sigma_Mode;

%% ==========================================================
%% 核心函数定义 (按伪代码补全为可运行实现)
%% ==========================================================

function [Model, Stats] = Train_MNSDIPCA_old(X_curr, X_hist, s, l, lambda1, rho_w, rho_beta)
    % 对应论文 Algorithm 2: Offline Training Procedure
    %#ok<INUSD> % lambda1, rho_w, rho_beta 在简化实现中未直接使用
    
    % Step 1: 归一化处理
    % 注意：论文提到历史数据和当前数据分别归一化，然后合并
    X_curr_norm = zscore(X_curr);
    if ~isempty(X_hist)
        X_hist_norm = zscore(X_hist);
        X_K = [X_hist_norm; X_curr_norm]; % 混合数据集 X^K
    else
        X_K = X_curr_norm;
    end
    
    [N_K, m] = size(X_K); %#ok<NASGU>
    
    % Step 2: 非线性映射 (Eq. 1)
    % Map to high-dimensional feature space
    X_phi_raw = Feature_Mapping(X_K); 
    
    % Step 3: 对高维特征归一化
    mu_phi = mean(X_phi_raw, 1);
    sigma_phi = std(X_phi_raw, 0, 1);
    sigma_phi(sigma_phi == 0) = 1;   % 避免除零
    X_phi_K = (X_phi_raw - mu_phi) ./ sigma_phi; % Normalized X_phi
    
    % Step 4: 运行 Algorithm 1 (ADMM) 获取参数 W, P, T
    % 这里采用“X_phi 上的 PCA”作为 MNSDIPCA 的简化实现，
    % 接口保持一致，方便后续替换为真实 ADMM。
    [W, P, T] = Algorithm_1_ADMM(X_phi_K, s, l, lambda1, rho_w, rho_beta);
    
    % Step 5: 建立 VAR 模型 (Eq. 18-20)
    % 构造 T 的滞后矩阵
    [T_target, T_lagged] = Construct_Lagged_Matrix(T, s);
    % 最小二乘求解 Theta (Eq. 19)
    Theta = (T_lagged' * T_lagged) \ (T_lagged' * T_target);
    % 计算动态残差 V (Eq. 21)
    T_pred = T_lagged * Theta;
    V = T_target - T_pred;
    
    % Step 6: 静态残差分析 (PCA on E) (Eq. 24)
    % 计算重构误差 E
    % 注意：X_phi 也要截取对应的时间段 (从 s+1 开始)
    X_phi_cut = X_phi_K(s+1:end, :);
    E = X_phi_cut - T_target * P'; 
    % 对 E 进行 PCA
    [P_r, ~, Latent_r] = pca(E); 
    % 这里的 Latent_r 即 Lambda_r (特征值)
    
    % Step 7: 对 V 进行 PCA 得到 Pv, Lambda_v (用于 Eq. 23)
    [P_v, ~, Latent_v] = pca(V);
    
    % 保存模型参数
    Model.W = W;
    Model.P = P;
    Model.Theta = Theta;
    Model.P_r = P_r; 
    Model.Lambda_r = Latent_r;
    Model.P_v = P_v; 
    Model.Lambda_v = Latent_v;
    Model.mu_phi = mu_phi;
    Model.sigma_phi = sigma_phi;
    Model.s = s;
    
    % Step 8: 计算训练集的统计量并用 KDE 确定控制限
    [Tr_T_phi, Tr_T_c] = Calculate_Indices(V, E, Model);
    
    % 使用经验分位数近似 99% 控制限（若需要 KDE，可在此替换）
    Tr_T_phi = Tr_T_phi(~isnan(Tr_T_phi));
    Tr_T_c   = Tr_T_c(~isnan(Tr_T_c));
    if isempty(Tr_T_phi) || isempty(Tr_T_c)
        error('Train_MNSDIPCA: 训练统计量为空，无法估计控制限。');
    end
    Tr_T_phi_sorted = sort(Tr_T_phi);
    Tr_T_c_sorted   = sort(Tr_T_c);
    idx_phi = max(1, round(0.99 * numel(Tr_T_phi_sorted)));
    idx_c   = max(1, round(0.99 * numel(Tr_T_c_sorted)));
    Stats.Thresh_T_phi = Tr_T_phi_sorted(idx_phi);
    Stats.Thresh_T_c   = Tr_T_c_sorted(idx_c);
end

function [W_mat, P_mat, T_mat] = Algorithm_1_ADMM(X_phi, s, l, lambda1, rho_w, rho_beta) %#ok<INUSD>
    % 对应论文 Algorithm 1: Solution of MNSDIPCA Based on ADMM
    % 简化实现：在非线性特征空间 X_phi 上做 PCA，取前 l 个主成分。
    %
    % 若要替换为论文中的 ADMM，需要在此处按照 Eq. (7)-(17)
    % 推导 w 和 beta 的更新，并将 PCA 部分替换为 MNSDIPCA 的求解。
    
    [N, M] = size(X_phi); %#ok<ASGLU>
    
    % PCA
    [Coeff, Score, ~] = pca(X_phi);
    
    l_eff = min(l, size(Coeff, 2));
    W_mat = Coeff(:, 1:l_eff);       % 视作投影方向
    P_mat = W_mat;                   % 在简化实现下，加载矩阵与投影方向相同
    T_mat = Score(:, 1:l_eff);       % 潜变量矩阵
end

function [T_target, T_lagged] = Construct_Lagged_Matrix(T, s)
    % 构造 VAR(s) 所需的滞后矩阵
    % 输入：
    %   T: N x l 的潜变量矩阵
    %   s: 滞后阶数
    % 输出：
    %   T_target: (N-s) x l，目标向量 t(k)
    %   T_lagged: (N-s) x (l*s)，拼接的 [t(k-1); ...; t(k-s)]
    
    [N, l] = size(T);
    if N <= s
        error('Construct_Lagged_Matrix: 数据长度 N=%d 需要大于滞后阶数 s=%d。', N, s);
    end
    
    T_target = T(s+1:N, :);
    T_lagged = zeros(N - s, l * s);
    
    for k = s+1:N
        row = [];
        for j = 1:s
            row = [row, T(k - j, :)]; %#ok<AGROW>
        end
        T_lagged(k - s, :) = row;
    end
end

function [T_phi_vals, T_c_vals] = Calculate_Indices(V, E, Model)
    % 计算训练集上的动态指标 T_phi^2 和静态指标 T_c^2
    %
    % 输入：
    %   V: (N-s) x l 的动态残差矩阵
    %   E: (N-s) x M 的静态残差矩阵
    %   Model: 包含 P_v, Lambda_v, P_r, Lambda_r 等
    %
    % 输出：
    %   T_phi_vals: N-s x 1 的 T_phi^2 序列
    %   T_c_vals:   N-s x 1 的 T_c^2 序列
    
    Phi_v = Construct_Phi(Model.P_v, Model.Lambda_v, 0);
    Phi_c = Construct_Phi(Model.P_r, Model.Lambda_r, 0);
    
    N_s = size(V, 1);
    T_phi_vals = zeros(N_s, 1);
    T_c_vals   = zeros(N_s, 1);
    
    for k = 1:N_s
        v_k = V(k, :)';
        e_k = E(k, :)';
        T_phi_vals(k) = v_k' * Phi_v * v_k;
        T_c_vals(k)   = e_k' * Phi_c * e_k;
    end
end

function Phi = Construct_Phi(P, Lambda, ~)
    % 根据 PCA 结果构造 T^2 型统计量中的加权矩阵 Phi
    %
    % 这里采用常见的 T^2 形式：Phi = P * Lambda^{-1} * P'
    % 你可以根据论文中的 Eq. (23) / (26) 替换为更精确的形式。
    
    if isempty(P) || isempty(Lambda)
        Phi = [];
        return;
    end
    
    % 只使用非零特征值对应的主元
    Lambda = Lambda(:);
    idx = Lambda > 0;
    P_use = P(:, idx);
    Lambda_use = Lambda(idx);
    
    invLambda = 1 ./ Lambda_use;
    Phi = P_use * diag(invLambda) * P_use';
end

function Representative_Data = Data_Selection(X, alpha_sim)
    % 对应论文 Section III-A: Selection of Representative Data
    % Eq. 8: Cosine Similarity
    
    [N, ~] = size(X);
    Indices = 1:N;
    Selected_Indices = [];
    
    if N == 0
        Representative_Data = [];
        return;
    end
    
    % 1. 随机选一个起始
    idx = randi(N);
    Selected_Indices = [Selected_Indices, idx]; %#ok<AGROW>
    Indices(Indices == idx) = []; % 移除
    
    % 循环筛选
    while ~isempty(Indices)
        % 随机选一个样本 xj
        curr_ptr = randi(length(Indices));
        idx_j = Indices(curr_ptr);
        x_j = X(idx_j, :)';
        
        keep = true;
        % 计算与已选集合中每个样本的相似度
        for k = 1:length(Selected_Indices)
            x_i = X(Selected_Indices(k), :)';
            % Eq. 8
            denom = (norm(x_i) * norm(x_j));
            if denom == 0
                S_cos = 0;
            else
                S_cos = abs(x_i' * x_j) / denom;
            end
            
            if S_cos > alpha_sim
                % 相似度太高，丢弃
                keep = false;
                break;
            end
        end
        
        if keep
            Selected_Indices = [Selected_Indices, idx_j]; %#ok<AGROW>
        end
        
        % 无论是否保留，都从待选池中移除（论文逻辑：check X until null）
        Indices(curr_ptr) = [];
    end
    
    Representative_Data = X(Selected_Indices, :);
    fprintf('Selected %d representative samples out of %d.\n', length(Selected_Indices), N);
end

function X_phi = Feature_Mapping_old(X)
    % 对应论文 Eq. 1: Nonlinear Mapping function
    % 构造二次多项式特征：
    % [x_m^2 ... x_1^2, x_m*x_{m-1} ... x_2*x_1, x_m ... x_1]
    
    [N, m] = size(X); %#ok<ASGLU>
    
    % 1. 线性项
    Linear_Part = fliplr(X); % x_m ... x_1
    
    % 2. 平方项
    Squared_Part = fliplr(X.^2); % x_m^2 ... x_1^2
    
    % 3. 交叉项 (Cross products)
    Cross_Part = [];
    for i = m:-1:2
        for j = i-1:-1:1
            Cross_Part = [Cross_Part, X(:, i) .* X(:, j)]; %#ok<AGROW>
        end
    end
    
    X_phi = [Squared_Part, Cross_Part, Linear_Part];
end

function Results = Online_Monitoring_old(X_test, Model, Stats)
    % 对应论文 Algorithm 3: Online Monitoring Procedure
    
    if isempty(X_test)
        Results.T_phi = [];
        Results.T_c = [];
        return;
    end
    
    % 1. 预处理 (使用训练集的 mu_phi, sigma_phi)
    % 先做非线性映射
    X_test_phi_raw = Feature_Mapping(X_test);
    % 再归一化
    sigma_phi = Model.sigma_phi;
    sigma_phi(sigma_phi == 0) = 1;
    X_test_phi = (X_test_phi_raw - Model.mu_phi) ./ sigma_phi;
    
    [N_test, ~] = size(X_test_phi);
    s = Model.s;
    
    if N_test <= s
        warning('Online_Monitoring: 测试样本数 N_test=%d 不足以支持滞后阶数 s=%d。', N_test, s);
    end
    
    T_phi_list = zeros(N_test, 1);
    T_c_list = zeros(N_test, 1);
    
    % 提前构造 Phi_v 和 Phi_c
    Phi_v = Construct_Phi(Model.P_v, Model.Lambda_v, Stats.Thresh_T_phi);
    Phi_c = Construct_Phi(Model.P_r, Model.Lambda_r, Stats.Thresh_T_c);
    
    % 从第 s+1 个样本开始监测 (因为需要历史数据做 VAR 预测)
    for k = s+1 : N_test
        % 当前时刻向量
        x_phi_k = X_test_phi(k, :)';
        
        % 2. 计算潜变量 t (Eq. 2)
        t_k = Model.W' * x_phi_k;
        
        % 3. VAR 预测 (Eq. 20)
        % 获取过去 s 个时刻的 t
        t_hist = [];
        for j = 1:s
            t_prev = Model.W' * X_test_phi(k - j, :)';
            t_hist = [t_hist; t_prev]; %#ok<AGROW>
        end
        t_pred = Model.Theta' * t_hist; % 注意 Theta 维度匹配
        
        % 4. 计算残差
        v_k = t_k - t_pred; % 动态残差 (Eq. 21)
        e_k = x_phi_k - Model.P * t_k; % 静态残差 (Eq. 24)
        
        % 5. 计算统计量 (Eq. 22 & Eq. 25)
        T_phi_list(k) = v_k' * Phi_v * v_k;
        T_c_list(k)   = e_k' * Phi_c * e_k;
    end
    
    Results.T_phi = T_phi_list;
    Results.T_c = T_c_list;
end

function [X_train, X_test] = load_TE_data_internal(mode_id)
    % 读取 TE 多工况数据，按文件顺序划分训练 / 测试集。
    %
    % 输入：
    %   mode_id: 1, 2, 3, 4 对应 M1/M2/M3/M4 文件夹
    %
    % 输出：
    %   X_train, X_test: 按行拼接的样本矩阵 (样本数 x 变量数)
    %
    % 注意：
    %   - 当前实现：将该模式下所有 *.mat 文件按名称排序后，
    %     前 70% 文件拼成训练集，后 30% 文件拼成测试集。
    %   - 若论文中有更精确的划分方式，请在此函数中修改。
    
    if nargin < 1
        error('load_TE_data: 需要提供 mode_id (1~4)。');
    end
    
    folder_name = sprintf('TE_data% sM%d', filesep, mode_id);
    if ~isfolder(folder_name)
        error('load_TE_data: 数据文件夹不存在: %s', folder_name);
    end
    
    files = dir(fullfile(folder_name, '*.mat'));
    if isempty(files)
        error('load_TE_data: 在 %s 中未找到任何 .mat 文件。', folder_name);
    end
    
    % 按名称排序，保证 m1d00, m1d01, ... 的顺序
    [~, idx_sort] = sort({files.name});
    files = files(idx_sort);
    
    % 简单的 70%/30% 划分（同时做行下采样以控制内存消耗）
    num_files = numel(files);
    num_train_files = max(1, floor(0.7 * num_files));
    
    all_data_train = [];
    all_data_test  = [];
    
    % 行下采样步长（例如 15 表示每 15 个样本取 1 个）
    % 你可以根据自己机器内存情况调整该参数
    row_step = 15;
    
    for k = 1:num_files
        fpath = fullfile(folder_name, files(k).name);
        % 变量名与文件名相同（去掉 .mat 后缀），例如 m1d00.mat -> m1d00
        [~, base_name, ~] = fileparts(files(k).name);
        % 使用统一的 TE 预处理函数：变量选择 + 截断 + 标准化
        Y_k = load_tep_data(fpath, base_name, []);  % [features x samples]
        X_k = Y_k.';  % 转成 [samples x features] 以适配后续流程
        if ~isfloat(X_k)
            X_k = double(X_k);
        end
        % 行下采样，减少样本数以避免特征映射时内存不足
        if row_step > 1
            X_k = X_k(1:row_step:end, :);
        end
        if k <= num_train_files
            all_data_train = [all_data_train; X_k]; %#ok<AGROW>
        else
            all_data_test  = [all_data_test;  X_k]; %#ok<AGROW>
        end
    end
    
    X_train = all_data_train;
    X_test  = all_data_test;
    
    fprintf('Mode %d: Loaded %d train samples, %d test samples.\n', ...
            mode_id, size(X_train, 1), size(X_test, 1));
end
