function step4_dgcdl_forgetting_number()
% STEP4_DGCDL_FORGETTING_NUMBER 第4步：DgCDL数值数据遗忘率评估。
%
% 当前脚本用途：
%   从现有DgCDL数值消融脚本中提取完整AAR+PSP训练流程，仅训练完整
%   DgCDL，不重复训练三个消融变体。脚本保存5阶段字典，并使用统一
%   离线回溯控制限评价历史工况监测准确率和总体遗忘率。
%
% 输入：
%   ../number_data/中的5个训练集、5个正常测试集和5个故障测试集。
%
% 输出：
%   输出目录：当前文件夹/results/
%   dgcdl_forgetting_results.json（便于直接查看的主要结果）
%   dgcdl_forgetting_results.mat（保留字典变量的内部缓存）
%   dgcdl_forgetting_summary.csv
%   dgcdl_forgetting_detail.csv
%   dgcdl_final_historical_backtest.csv

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);

    fprintf('\n========== 第4步：DgCDL遗忘率评估 ==========\n');
    data = load_number_forgetting_data(data_root);

    params = struct();
    params.K = 16;
    params.sparsity = 3;
    params.initial_iterations = 50;
    params.current_iterations = 30;
    params.lambda = 1;
    params.energy_threshold = 0.90;

    seed_list = 42:46;
    n_repeats = numel(seed_list);
    n_modes = data.n_modes;
    dictionary_histories = cell(n_repeats, n_modes);

    for repeat = 1:n_repeats
        fprintf('\nDgCDL训练：重复 %d/%d，随机种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        rng(seed_list(repeat));
        history = train_dgcdl_history(data.train, params);
        dictionary_histories(repeat, :) = history(:)';
    end

    [result, summary_table, detail_table, final_table] = ...
        evaluate_forgetting_history('DgCDL', dictionary_histories, ...
        data, params.sparsity, 0.99, seed_list);
    result.algorithm_parameters = params;
    result.normalization_mu = data.mu;
    result.normalization_sigma = data.sigma;

    save_forgetting_outputs(output_dir, 'dgcdl', result, ...
        summary_table, detail_table, final_table);
    fprintf('DgCDL结果已保存到：%s\n', output_dir);
end

function history = train_dgcdl_history(training_data, params)
    n_modes = numel(training_data);
    n_features = size(training_data{1}, 1);
    history = cell(n_modes, 1);

    D_initial = randn(n_features, params.K);
    D_initial = D_initial ./ max(vecnorm(D_initial), 1e-12);
    [D_previous, ~] = forgetting_ksvd(training_data{1}, D_initial, ...
        params.sparsity, params.initial_iterations);
    history{1} = D_previous;

    for mode = 2:n_modes
        Y = training_data{mode};
        D_new_initial = randn(n_features, params.K);
        D_new_initial = D_new_initial ./ ...
            max(vecnorm(D_new_initial), 1e-12);
        [D_current, ~] = forgetting_ksvd(Y, D_new_initial, ...
            params.sparsity, params.current_iterations);

        [~, S_old, V_old] = svd(D_previous, 'econ');
        old_scores = sum(abs(V_old) .* diag(S_old)', 2);
        [~, old_order] = sort(old_scores, 'descend');
        old_energy = cumsum(old_scores(old_order)) / sum(old_scores);
        old_count = find(old_energy >= params.energy_threshold, 1, 'first');
        unimportant_old = old_order(old_count+1:end);

        [~, S_new, V_new] = svd(D_current, 'econ');
        new_scores = sum(abs(V_new) .* diag(S_new)', 2);
        [~, new_order] = sort(new_scores, 'descend');
        new_energy = cumsum(new_scores(new_order)) / sum(new_scores);
        new_count = find(new_energy >= params.energy_threshold, 1, 'first');
        important_new = new_order(1:new_count);

        D_fused = D_previous;
        replace_count = min(numel(unimportant_old), numel(important_new));
        if replace_count > 0
            D_fused(:, unimportant_old(1:replace_count)) = ...
                D_current(:, important_new(1:replace_count));
        end

        X = forgetting_omp(D_fused, Y, params.sparsity);
        [U_current, S_current, ~] = svd(D_current, 'econ');
        singular_values = diag(S_current);
        cumulative_energy = cumsum(singular_values.^2) / ...
            sum(singular_values.^2);
        locked_dimension = find(cumulative_energy >= ...
            params.energy_threshold, 1, 'first');
        U_locked = U_current(:, 1:locked_dimension);
        projector = U_locked * U_locked';

        A = params.lambda * (projector' * projector);
        B = X * X';
        C = params.lambda * (projector' * projector) * D_fused + ...
            Y * X';
        D_updated = sylvester(A, B, C);
        norms = vecnorm(D_updated);
        norms(norms < 1e-12) = 1;
        D_updated = D_updated ./ norms;

        history{mode} = D_updated;
        D_previous = D_updated;
    end
end
