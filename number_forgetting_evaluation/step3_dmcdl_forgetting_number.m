function step3_dmcdl_forgetting_number()
% STEP3_DMCDL_FORGETTING_NUMBER 第3步：DMCDL数值数据遗忘率评估。
%
% 当前脚本用途：
%   将现有DMCDL-TE双记忆训练流程移植到5工况number_data。每个阶段
%   使用当前工况数据与DMCDL自身的代表性回放样本更新字典，保存5个
%   阶段字典，再使用统一离线回溯控制限完成遗忘率评价。
%
% 输入：
%   1) ../number_data/中的训练和测试数据；
%   2) ../DMCDL_TE/dmcdl_initial.m；
%   3) ../DMCDL_TE/dmcdl_incremental.m及omp.m。
%
% 输出：
%   输出目录：当前文件夹/results/
%   dmcdl_forgetting_results.json（便于直接查看的主要结果）
%   dmcdl_forgetting_results.mat（保留字典变量的内部缓存）
%   dmcdl_forgetting_summary.csv
%   dmcdl_forgetting_detail.csv
%   dmcdl_final_historical_backtest.csv

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    output_dir = fullfile(this_dir, 'results');
    dmcdl_dir = fullfile(repo_root, 'DMCDL_TE');
    addpath(this_dir, dmcdl_dir);

    fprintf('\n========== 第3步：DMCDL遗忘率评估 ==========\n');
    data = load_number_forgetting_data(data_root);

    params = struct();
    params.K = 16;
    params.sparsity = 3;
    params.iterations = 100;
    params.lambda_x = 1e-1;
    params.lambda_1 = 1e-6;
    params.zeta = 1e-12;
    params.memory_per_mode = 100;

    seed_list = 42:46;
    n_repeats = numel(seed_list);
    n_modes = data.n_modes;
    dictionary_histories = cell(n_repeats, n_modes);

    for repeat = 1:n_repeats
        fprintf('\nDMCDL训练：重复 %d/%d，随机种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        rng(seed_list(repeat));
        history = train_dmcdl_history(data.train, params);
        dictionary_histories(repeat, :) = history(:)';
    end

    [result, summary_table, detail_table, final_table] = ...
        evaluate_forgetting_history('DMCDL', dictionary_histories, ...
        data, params.sparsity, 0.99, seed_list);
    result.algorithm_parameters = params;
    result.normalization_mu = data.mu;
    result.normalization_sigma = data.sigma;

    save_forgetting_outputs(output_dir, 'dmcdl', result, ...
        summary_table, detail_table, final_table);
    fprintf('DMCDL结果已保存到：%s\n', output_dir);
end

function history = train_dmcdl_history(training_data, params)
    n_modes = numel(training_data);
    history = cell(n_modes, 1);

    Y = training_data{1};
    [D, X, ~, W] = dmcdl_initial(Y, params.K, params.sparsity, ...
        params.iterations, params.lambda_1, params.zeta);
    W(~isfinite(W)) = 0;
    internal_limit = estimate_internal_limit(Y, D, X);
    replay = select_replay_samples(Y, D, X, internal_limit, ...
        params.memory_per_mode);
    replay_all = replay;
    history{1} = D;

    for mode = 2:n_modes
        Y_current = training_data{mode};
        n_current = size(Y_current, 2);
        Y_update = [Y_current, replay_all];
        [D, X_update] = dmcdl_incremental(D, W, Y_update, ...
            params.K, params.sparsity, params.iterations, params.lambda_x);
        internal_limit = estimate_internal_limit(Y_update, D, X_update);
        X_current = X_update(:, 1:n_current);
        replay = select_replay_samples(Y_current, D, X_current, ...
            internal_limit, params.memory_per_mode);
        replay_all = [replay_all, replay]; %#ok<AGROW>
        W = compute_dmcdl_weights(X_update, params.lambda_1);
        history{mode} = D;
    end
end

function limit = estimate_internal_limit(Y, D, X)
    residuals = sum((Y - D * X).^2, 1);
    residuals = residuals(isfinite(residuals));
    try
        limit = ksdensity(residuals(:), 0.99, ...
            'Function', 'icdf', 'Kernel', 'normal');
    catch
        limit = quantile(residuals, 0.99);
    end
end

function replay = select_replay_samples(Y, D, X, limit, memory_size)
    center = mean(Y, 2);
    center_distance = sum((Y - center).^2, 1);
    central_count = ceil(memory_size / 2);
    [~, central_indices] = mink(center_distance, central_count);

    residuals = sum((Y - D * X).^2, 1);
    residuals(~isfinite(residuals)) = max(residuals(isfinite(residuals)));
    boundary_distance = abs(residuals - limit);
    [~, boundary_indices] = mink(boundary_distance, ...
        memory_size - numel(central_indices));
    selected = unique([central_indices, boundary_indices], 'stable');
    replay = Y(:, selected);
end

function W = compute_dmcdl_weights(X, lambda_weight)
    weights = sum(X.^2, 2);
    if max(weights) > 0
        weights = weights / max(weights);
    end
    W = lambda_weight * diag(weights);
end
