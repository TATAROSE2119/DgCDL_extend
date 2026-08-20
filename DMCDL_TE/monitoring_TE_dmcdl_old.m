%% DMCDL-TE 鐩戞祴瀹為獙锛歍E 鏁版嵁闆?(M1鈥揗3, 21 涓晠闅?
% 浣跨敤 DMCDL_learn_D_TE.m 璁粌寰楀埌鐨勬渶缁堝瓧鍏革紝瀵?TE 鏁版嵁闆嗕腑
% M1/M2/M3 涓変釜妯″紡涓嬬殑 21 绉嶆晠闅滆繘琛岀洃娴嬨€?% 姣忎釜鏁呴殰 f锛氬皢 M1 鐨?d(f)銆丮2 鐨?d(f)銆丮3 鐨?d(f) 鍦ㄦ椂闂磋酱涓婃嫾鎺ワ紝
% 寰楀埌涓€涓?SPE (R 缁熻閲? 鐩戞祴鏇茬嚎锛屽叡鐢熸垚 21 涓洃娴嬪浘銆?
clc; clear; close all;
rng(42);

fprintf('========== DMCDL-TE 路 TE 鏁版嵁闆嗙洃娴嬪疄楠?==========\n');

%% 1. 鍔犺浇 / 鐢熸垚 TE 鏈€缁堝瓧鍏?fprintf('1. 鍔犺浇 DMCDL-TE 鏈€缁堝瓧鍏?..\n');

dict_file = 'D_final_TE_dmcdl.mat';
if exist(dict_file, 'file')
    load(dict_file, 'D_final_te');
    D_K = D_final_te;
    fprintf('   鉁?宸插姞杞芥渶缁堝瓧鍏? %s\n', dict_file);
else
    fprintf('   脳 鏈壘鍒?%s锛岃皟鐢?DMCDL_learn_D_TE 閲嶆柊璁粌...\n', dict_file);
    this_dir = fileparts(mfilename('fullpath'));
    run(fullfile(this_dir, 'DMCDL_learn_D_TE.m'));
    if ~exist(dict_file, 'file')
        error('monitoring_TE_dmcdl:DictNotFound', ...
              '杩愯 DMCDL_learn_D_TE 鍚庝粛鏈壘鍒?%s锛岃妫€鏌ヨ矾寰勩€?, dict_file);
    end
    load(dict_file, 'D_final_te');
    D_K = D_final_te;
    fprintf('   鉁?閲嶆柊璁粌骞跺姞杞芥渶缁堝瓧鍏? %s\n', dict_file);
end

fprintf('   瀛楀吀灏哄: %dx%d\n', size(D_K, 1), size(D_K, 2));

% 涓庤缁冩椂淇濇寔涓€鑷?sparsity = 3;
long_len = 3000;

%% 2. 瀹氫綅 TE_data 鏍圭洰褰?fprintf('\n2. 瀹氫綅 TE_data 鐩綍...\n');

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
          '鏈兘鍦ㄥ綋鍓嶇洰褰曞強鍏朵笂绾?4 灞傚唴鎵惧埌 TE_data 鐩綍銆?);
end
fprintf('   TE_data 鏍圭洰褰? %s\n', te_root);

%% 3. 鏋勯€犺缁冮泦 (M1/M2/M3 鐨?d00) 骞朵及璁?R 闃堝€?fprintf('\n3. 鏋勯€犺缁冮泦骞朵及璁?SPE 闃堝€?..\n');

Y_train = [];

mat_M1_00 = fullfile(te_root, 'M1', 'm1d00.mat');
mat_M2_00 = fullfile(te_root, 'M2', 'm2d00.mat');
mat_M3_00 = fullfile(te_root, 'M3', 'm3d00.mat');

Y_M1_00 = load_tep_data(mat_M1_00, 'm1d00', long_len);
Y_M2_00 = load_tep_data(mat_M2_00, 'm2d00', long_len);
Y_M3_00 = load_tep_data(mat_M3_00, 'm3d00', long_len);

Y_train = [Y_M1_00, Y_M2_00, Y_M3_00];  % [鐗瑰緛 脳 鏍锋湰]

fprintf('   璁粌闆嗗昂瀵? %dx%d (鐗瑰緛脳鏍锋湰)\n', size(Y_train, 1), size(Y_train, 2));

% OMP 缂栫爜 + R 缁熻閲?(SPE)
R_train = zeros(1, size(Y_train, 2));
for i = 1:size(Y_train, 2)
    y = Y_train(:, i);
    x = omp(D_K, y, sparsity);
    R_train(i) = norm(y - D_K * x, 2)^2;
end

% KDE 浼拌 99% 缃俊姘村钩鐨勬帶鍒朵笂闄?alpha = 0.01;
[f_R, xi_R] = ksdensity(R_train, 'Function', 'cdf');
idx_R = find(f_R >= 1 - alpha, 1, 'first');
R_limit = xi_R(idx_R);

fprintf('   璁粌鏍锋湰鏁? %d\n', numel(R_train));
fprintf('   R_train 鑼冨洿: [%.6f, %.6f]\n', min(R_train), max(R_train));
fprintf('   SPE 鎺у埗涓婇檺 (99%%): %.6f\n', R_limit);

%% 4. 21 绉嶆晠闅滅殑 M1/M2/M3 鎷兼帴鐩戞祴
fprintf('\n4. 21 绉嶆晠闅滅殑鎷兼帴鐩戞祴 (M1鈫扢2鈫扢3)...\n');

n_faults = 21;
R_fault_all = cell(n_faults, 1);
fault_alarm_ratio = zeros(n_faults, 1);

for f = 1:n_faults
    fprintf('   鏁呴殰 %02d: 鍔犺浇 M1/M2/M3 鏁版嵁...\n', f);
    fault_id = sprintf('%02d', f);

    % M1, M2, M3 瀵瑰簲鏁呴殰鏁版嵁
    var_M1 = ['m1d' fault_id];
    var_M2 = ['m2d' fault_id];
    var_M3 = ['m3d' fault_id];

    mat_M1 = fullfile(te_root, 'M1', [var_M1 '.mat']);
    mat_M2 = fullfile(te_root, 'M2', [var_M2 '.mat']);
    mat_M3 = fullfile(te_root, 'M3', [var_M3 '.mat']);

    Y_M1 = load_tep_data(mat_M1, var_M1, long_len);
    Y_M2 = load_tep_data(mat_M2, var_M2, long_len);
    Y_M3 = load_tep_data(mat_M3, var_M3, long_len);

    % 鏃堕棿杞存嫾鎺? M1 鈫?M2 鈫?M3
    Y_fault = [Y_M1, Y_M2, Y_M3];   % [鐗瑰緛 脳 鏍锋湰]

    n1 = size(Y_M1, 2);
    n2 = size(Y_M2, 2);
    n3 = size(Y_M3, 2);

    fprintf('      M1: %d 鏍锋湰, M2: %d 鏍锋湰, M3: %d 鏍锋湰, 鍚堣: %d\n', ...
            n1, n2, n3, size(Y_fault, 2));

    % 璁＄畻 SPE (R 缁熻閲?
    R_fault = zeros(1, size(Y_fault, 2));
    for i = 1:size(Y_fault, 2)
        y = Y_fault(:, i);
        x = omp(D_K, y, sparsity);
        R_fault(i) = norm(y - D_K * x, 2)^2;
    end
    R_fault_all{f} = R_fault;

    % 鎶ヨ鐜?(鏁翠釜鎷兼帴搴忓垪涓秴杩?R_limit 鐨勬瘮渚?
    n_total = numel(R_fault);
    n_alarm = sum(R_fault > R_limit);
    fault_alarm_ratio(f) = n_alarm / max(n_total, 1);

    fprintf('      鏁呴殰 %02d 鎶ヨ鐜? %.4f (%d / %d)\n', ...
            f, fault_alarm_ratio(f), n_alarm, n_total);

    % 缁樺埗鐩戞祴鍥?    figure('Position', [100, 100, 1200, 400]);
    plot(R_fault, 'b-', 'LineWidth', 1);
    hold on;
    yline(R_limit, '--r', 'LineWidth', 2);

    % 鏍囧嚭 M1/M2/M3 鐨勫垎鐣?    xline(n1,  '--k', 'LineWidth', 1);
    xline(n1+n2, '--k', 'LineWidth', 1);

    xlabel('鏃堕棿鏍锋湰 (M1 \rightarrow M2 \rightarrow M3)');
    ylabel('SPE (R 缁熻閲?');
    title(sprintf('DMCDL-TE 鐩戞祴鏇茬嚎 路 鏁呴殰 %02d', f), 'FontSize', 12);
    legend({'R_{fault}', 'R_{limit}'}, 'Location', 'best');
    grid on;

    % 淇濆瓨鍥惧儚
    fig_name = sprintf('dmcdl_te_fault%02d_SPE.fig', f);
    savefig(fig_name);
    fprintf('      鐩戞祴鍥惧凡淇濆瓨涓? %s\n', fig_name);
end

%% 5. 姹囨€诲苟淇濆瓨鐩戞祴缁撴灉
fprintf('\n5. 淇濆瓨鐩戞祴缁撴灉...\n');

dmcdl_te_monitoring_results = struct();
dmcdl_te_monitoring_results.method          = 'DMCDL_TE';
dmcdl_te_monitoring_results.dictionary_size = size(D_K);
dmcdl_te_monitoring_results.sparsity        = sparsity;
dmcdl_te_monitoring_results.R_limit         = R_limit;
dmcdl_te_monitoring_results.R_train         = R_train;
dmcdl_te_monitoring_results.alpha           = alpha;
dmcdl_te_monitoring_results.R_fault_all     = R_fault_all;
dmcdl_te_monitoring_results.fault_alarm_ratio = fault_alarm_ratio;

save('dmcdl_te_monitoring_results.mat', 'dmcdl_te_monitoring_results');
fprintf('   鐩戞祴缁撴灉宸蹭繚瀛樺埌: dmcdl_te_monitoring_results.mat\n');

fprintf('\n========== DMCDL-TE 鐩戞祴瀹為獙瀹屾垚 ==========\n');

%% 鏈湴鍑芥暟锛歍E 鏁版嵁鍔犺浇涓庨澶勭悊锛堜笌 DMCDL_learn_D_TE 涓€鑷达級
function Y = load_tep_data(mat_path, var_name, long_len)
    % 浠?TE .mat 鏂囦欢鍔犺浇鎸囧畾鍙橀噺锛屽苟鎵ц锛?    % 1) 鍒犻櫎鍒楃储寮?46銆?0銆?3:end (瀵瑰簲 Python 涓殑 45,49,52:end)
    % 2) 鎴彇鍓?long_len 涓椂闂寸偣
    % 3) 瀵规瘡涓彉閲忓仛闆跺潎鍊?+ 鍗曚綅鏍囧噯宸爣鍑嗗寲
    % 4) 杈撳嚭 [鐗瑰緛 脳 鏍锋湰] 鏍煎紡

    data_struct = load(mat_path, var_name);
    X = data_struct.(var_name);  % [鏃堕棿 脳 鍙橀噺]

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    % 鍒犻櫎鎸囧畾鍒?    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    % 鏃堕棿鎴彇
    X = X(1:long_len, :);

    % 鏍囧噯鍖?    mu = mean(X, 1);
    sigma = std(X, 0, 1);
    sigma(sigma < 1e-8) = 1e-8;
    X = (X - mu) ./ sigma;

    % 杞负 [鐗瑰緛 脳 鏍锋湰]
    Y = X.';
end

