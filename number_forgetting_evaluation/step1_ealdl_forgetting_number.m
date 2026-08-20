function step1_ealdl_forgetting_number()
% STEP1_EALDL_FORGETTING_NUMBER 第1步：EaLDL数值数据遗忘率评估。
%
% 当前脚本用途：
%   在5工况number_data上按工况1到工况5依次训练EaLDL，保存每个
%   增量阶段的字典，并采用“当前阶段字典回算截至当前阶段全部正常
%   训练数据”的离线KDE控制限计算方法完成历史工况回测。
%
% 输入：
%   1) ../number_data/mode*_train.mat；
%   2) ../number_data/mode*_test_normal.mat；
%   3) ../number_data/mode*_test_fault.mat；
%   4) ../EaLDL_number/中的EaLDL训练函数。
%
% 输出：
%   输出目录：当前文件夹/results/
%   ealdl_forgetting_results.json（便于直接查看的主要结果）
%   ealdl_forgetting_results.mat（保留字典变量的内部缓存）
%   ealdl_forgetting_summary.csv
%   ealdl_forgetting_detail.csv
%   ealdl_final_historical_backtest.csv

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    output_dir = fullfile(this_dir, 'results');
    ealdl_dir = fullfile(repo_root, 'EaLDL_number');
    addpath(this_dir, ealdl_dir);

    fprintf('\n========== 第1步：EaLDL遗忘率评估 ==========\n');
    data = load_number_forgetting_data(data_root);

    params = struct();
    params.K = 16;
    params.T = 3;
    params.xi = 100;
    params.lambda2 = 0.01;
    params.iter = 50;
    params.lambda1 = 0.1;

    seed_list = 42:46;
    n_repeats = numel(seed_list);
    n_modes = data.n_modes;
    dictionary_histories = cell(n_repeats, n_modes);

    for repeat = 1:n_repeats
        fprintf('\nEaLDL训练：重复 %d/%d，随机种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        rng(seed_list(repeat));
        history = train_ealdl_history(data.train, params);
        dictionary_histories(repeat, :) = history(:)';
    end

    [result, summary_table, detail_table, final_table] = ...
        evaluate_forgetting_history('EaLDL', dictionary_histories, ...
        data, params.T, 0.99, seed_list);
    result.algorithm_parameters = params;
    result.normalization_mu = data.mu;
    result.normalization_sigma = data.sigma;

    save_forgetting_outputs(output_dir, 'ealdl', result, ...
        summary_table, detail_table, final_table);
    fprintf('EaLDL结果已保存到：%s\n', output_dir);
end

function history = train_ealdl_history(training_data, params)
    n_modes = numel(training_data);
    history = cell(n_modes, 1);

    [D, omega_global, trajectory_previous] = ...
        train_initial_mode(training_data{1}, params);
    history{1} = D;

    for mode = 2:n_modes
        [D_new, omega_new, trajectory_new] = ...
            train_continuous_update(training_data{mode}, D, ...
            omega_global, params);
        omega_global = update_global_importance(omega_global, ...
            omega_new, trajectory_previous, trajectory_new, params);
        D = D_new;
        trajectory_previous = trajectory_new;
        history{mode} = D;
    end
end
