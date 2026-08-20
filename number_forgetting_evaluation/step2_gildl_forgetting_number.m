function step2_gildl_forgetting_number()
% STEP2_GILDL_FORGETTING_NUMBER 第2步：GILDL数值数据遗忘率评估。
%
% 当前脚本用途：
%   将现有GILDL-TE训练逻辑移植到5工况number_data，依次更新全局
%   信息约束字典并保存5阶段字典；随后使用统一离线回溯控制限完成
%   历史工况FDR、FAR、监测准确率和总体遗忘率评价。
%
% 输入：
%   ../number_data/中的5个训练集、5个正常测试集和5个故障测试集。
%
% 输出：
%   输出目录：当前文件夹/results/
%   gildl_forgetting_results.json（便于直接查看的主要结果）
%   gildl_forgetting_results.mat（保留字典变量的内部缓存）
%   gildl_forgetting_summary.csv
%   gildl_forgetting_detail.csv
%   gildl_final_historical_backtest.csv

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);

    fprintf('\n========== 第2步：GILDL遗忘率评估 ==========\n');
    data = load_number_forgetting_data(data_root);

    params = struct();
    params.K = 16;
    params.sparsity = 3;
    params.initial_iterations = 50;
    params.update_iterations = 30;
    params.lambda_protect = 1e-9;
    params.epsilon = 1e-8;
    params.zeta = 1e-2;

    seed_list = 42:46;
    n_repeats = numel(seed_list);
    n_modes = data.n_modes;
    dictionary_histories = cell(n_repeats, n_modes);

    for repeat = 1:n_repeats
        fprintf('\nGILDL训练：重复 %d/%d，随机种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        rng(seed_list(repeat));
        history = train_gildl_history(data.train, params);
        dictionary_histories(repeat, :) = history(:)';
    end

    [result, summary_table, detail_table, final_table] = ...
        evaluate_forgetting_history('GILDL', dictionary_histories, ...
        data, params.sparsity, 0.99, seed_list);
    result.algorithm_parameters = params;
    result.normalization_mu = data.mu;
    result.normalization_sigma = data.sigma;

    save_forgetting_outputs(output_dir, 'gildl', result, ...
        summary_table, detail_table, final_table);
    fprintf('GILDL结果已保存到：%s\n', output_dir);
end

function history = train_gildl_history(training_data, params)
    n_modes = numel(training_data);
    n_features = size(training_data{1}, 1);
    history = cell(n_modes, 1);

    D0 = randn(n_features, params.K);
    D0 = D0 ./ max(vecnorm(D0), 1e-12);
    [D, ~] = forgetting_ksvd(training_data{1}, D0, ...
        params.sparsity, params.initial_iterations);
    history{1} = D;

    omega_first = ones(params.K, 1);
    denominator_first = vecnorm(D - D0).'.^2 + params.zeta;
    weights = params.lambda_protect * ...
        diag(omega_first ./ denominator_first);

    for mode = 2:n_modes
        Y = training_data{mode};
        D_previous = D;
        omega = zeros(params.K, 1);

        for iteration = 1:params.update_iterations
            X = forgetting_omp(D, Y, params.sparsity);
            D_old = D;
            system_matrix = X * X' + weights + ...
                params.epsilon * eye(params.K);
            right_matrix = D_previous * weights + Y * X';
            if rcond(system_matrix) < 1e-12
                D = right_matrix * pinv(system_matrix);
            else
                D = right_matrix / system_matrix;
            end
            norms = vecnorm(D);
            norms(norms < 1e-12) = 1;
            D = D ./ norms;

            loss_before = norm(Y - D_old * X, 'fro')^2;
            loss_after = norm(Y - D * X, 'fro')^2;
            omega = omega + max(loss_before - loss_after, 0);
        end

        denominator = vecnorm(D - D_previous).'.^2 + params.zeta;
        weights = weights + params.lambda_protect * diag(omega ./ denominator);
        history{mode} = D;
    end
end
