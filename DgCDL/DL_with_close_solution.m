rng(42); % 固定随机种子便于复现
%% ===================== 1. 加载训练数据 =====================
load('mode1_train.mat');  % 得到变量 train_data，大小1000x8
Y = train_data';          % [8 x 1000]

%% ===================== 2. K-SVD 训练字典 ====================
n_atoms = 20;      % 字典原子数
sparsity = 2;      % 稀疏度
n_iter = 50;       % 迭代次数

% 字典初始化为标准正态分布+归一化
D_init = randn(8, n_atoms);
for k = 1:n_atoms
    D_init(:,k) = D_init(:,k) / norm(D_init(:,k));
end

% 训练
[Dictionary, ~] = ksvd_simple(Y, D_init, sparsity, n_iter);

%% ===================== 3. SVD分解与主方向空间锁定 =====================
[U, S, V] = svd(Dictionary, 'econ');
singular_values = diag(S);
energy = cumsum(singular_values.^2) / sum(singular_values.^2);
k_locked = find(energy >= 0.9, 1, 'first');
U_locked = U(:, 1:k_locked);

fprintf('主方向数目k_locked = %d\n', k_locked);
%disp('主方向（U_locked）已完成上锁，可用于后续持续学习约束！');

save('mode1_locked_basis.mat', 'U_locked');  % 保存上锁主方向

figure;
plot(singular_values, 'o-'); xlabel('奇异值序号'); ylabel('奇异值大小');
title('KSVD字典的奇异值谱');
grid on;

%% ========= 4. 增量引入mode2到mode5并持续训练字典 =============

all_modes = 5   ;    % 工况数
Dictionary_history = cell(all_modes, 1);
imp_idx_history = cell(all_modes, 1);
U_locked_history = cell(all_modes, 1);

% >>> 新增：保存每轮“刚替换后”的矩阵 D_m0
D_m0_history = cell(all_modes, 1);        % NEW
replace_map_history = cell(all_modes,1);  % NEW（记录替换索引）

Dictionary_history{1} = Dictionary;
U_locked_history{1} = U_locked;
D_prev = Dictionary;
U_locked_prev = U_locked;
k_locked_prev = k_locked;

lambda = 5;    % 主空间正则项系数
%micro_iter = 30; % 微调步数

%lr=1e-7;
subspace_changes = zeros(all_modes-1,1);   % 每一轮的主空间夹角

for mode = 2:all_modes
    fprintf('==== 进入持续学习：mode%d ====\n', mode);

    % === 1. 新mode独立KSVD训练新字典 ===
    fname = sprintf('mode%d_train.mat', mode);
    load(fname);    % 得到 train_data
    Y_new = train_data';   % [8 x 1000]
    n_atoms = size(D_prev,2);
    sparsity = 2;
    n_iter = 30;

    % 随机初始化
    D_init = randn(8, n_atoms);
    for k = 1:n_atoms
        D_init(:,k) = D_init(:,k) / norm(D_init(:,k));
    end
    [D_new, ~] = ksvd_simple(Y_new, D_init, sparsity, n_iter);

    % === 2. SVD分解旧/新字典，主原子判定 ===
    [Uo, So, Vo] = svd(D_prev, 'econ');

    % ---------【新增】这一轮“开始前”的主方向 U_before ----------
    sing_before = diag(So);
    energy_before = cumsum(sing_before.^2) / sum(sing_before.^2);
    k_before = find(energy_before >= 0.9, 1, 'first');     % 与你的锁定准则一致(90%能量)
    U_before = Uo(:, 1:k_before);
    % ---------------------------------------------------------

    S_diag = diag(So);
    V_weight = abs(Vo) * S_diag;
    [~, idx] = sort(V_weight, 'descend');
    V_weight_sorted = V_weight(idx);
    energy_cum = cumsum(V_weight_sorted) / sum(V_weight_sorted);
    k_important = find(energy_cum >= 0.9, 1, 'first');
    imp_idx_old = idx(1:k_important);       % 旧主原子
    unimp_idx_old = idx(k_important+1:end); % 旧次原子

    [~, S_new_tmp, V_new_tmp] = svd(D_new, 'econ');
    V_weight_new = abs(V_new_tmp) * diag(S_new_tmp);
    [~, idx_new] = sort(V_weight_new, 'descend');
    V_weight_sorted_new = V_weight_new(idx_new);
    energy_cum_new = cumsum(V_weight_sorted_new) / sum(V_weight_sorted_new);
    k_important_new = find(energy_cum_new >= 0.9, 1, 'first');
    imp_idx_new = idx_new(1:k_important_new);

    % === 3. 构建新字典（替换） ===
    D_fused = D_prev;
    replace_cnt = min(numel(imp_idx_new), numel(unimp_idx_old));
    if replace_cnt > 0
        D_fused(:, unimp_idx_old(1:replace_cnt)) = D_new(:, imp_idx_new(1:replace_cnt));
    end

    % === 4. 主方向空间正则化微调（主空间保护） ===
    % 这里保持你原有的锁定/保护方式
    U_locked = Uo(:, 1:k_locked_prev);
    P_locked = U_locked * U_locked';

    X = zeros(size(D_fused,2), size(Y_new,2));
    for n = 1:size(Y_new,2)
        X(:,n) = omp(D_fused, Y_new(:,n), sparsity);
    end

    A = lambda * (P_locked') * P_locked;
    B = X * X';
    C = lambda * (P_locked') * P_locked * D_prev + Y_new * X';
    D_fused = sylvester(A,B,C);

    for k = 1:size(D_fused,2)
        D_fused(:,k) = D_fused(:,k) / norm(D_fused(:,k));
    end

    % ---------【新增】这一轮“结束后”的主方向 U_after，并计算夹角 ----------
    [U_after_full, S_after, ~] = svd(D_fused, 'econ');
    sing_after = diag(S_after);
    energy_after = cumsum(sing_after.^2) / sum(sing_after.^2);
    k_after = find(energy_after >= 0.9, 1, 'first');

    % 取对齐的维度（避免维数不同）
    k_use = min(k_before, k_after);
    U_after = U_after_full(:, 1:k_use);
    U_before_use = U_before(:, 1:k_use);

    subspace_changes(mode-1) = subspace(U_before_use, U_after);
    % -----------------------------------------------------------------

    % === 5. 更新锁定主空间 & 留存历史 ===
    k_locked_new = k_after;                    % 与上面能量准则保持一致
    U_locked_new = U_after_full(:, 1:k_locked_new);

    Dictionary_history{mode} = D_fused;
    imp_idx_history{mode} = imp_idx_old;      % 可按需记录
    U_locked_history{mode} = U_locked_new;

    D_prev = D_fused;
    U_locked_prev = U_locked_new;
    k_locked_prev = k_locked_new;

    fprintf('mode%d主原子数=%d，主空间维度=%d，本轮夹角=%.4f\n', ...
        mode, k_important, k_locked_new, subspace_changes(mode-1));
end

disp('所有mode持续字典学习与双重保护已完成！');

%% ==================== 可视化字典变化热图与NMSC ====================
D1 = Dictionary_history{1};
Dlast = Dictionary_history{end};

save("Dlast.mat",'Dlast');

deltaD = Dlast - D1;

figure;
imagesc(deltaD);
colorbar;
xlabel('字典原子编号'); ylabel('观测量编号');
title('最终字典与mode1字典差分热图');
set(gca,'FontSize',12);

figure;
imagesc(abs(deltaD));
colorbar;
xlabel('字典原子编号'); ylabel('观测量编号');
title('字典原子绝对变化热图');
set(gca,'FontSize',12);

epsilon = 1e-8;
num = (Dlast - D1).^2;
den = D1.^2 + epsilon;
nmsc = mean(num(:) ./ den(:));
fprintf('归一化均方变化度（NMSC）: %.4f\n', nmsc);

% ============ 所有轮次主空间夹角的平均值 ============
avg_subspace_change = mean(subspace_changes);
fprintf('所有轮次主空间夹角变化度的平均值: %.4f\n', avg_subspace_change);

% 若需要可视化每轮夹角
figure; 
plot(2:all_modes, subspace_changes, 'o-','LineWidth',1.8);
xlabel('Mode'); ylabel('主空间夹角（弧度）');
title('每轮增量学习的主空间变化度');
grid on;


