function run_slssa_forgetting_number()
% RUN_SLSSA_FORGETTING_NUMBER SLSSA数值数据遗忘率评估。
%
% 当前脚本用途：
%   在5工况number_data上按M1至M5依次训练SLSSA，保存每个阶段的
%   投影模型。每个阶段结束后，使用当前阶段模型重新计算截至该阶段
%   全部正常训练数据的T^2统计量，并以99% KDE估计统一控制限；随后
%   回测已经学习的正常/故障测试集，计算监测准确率和总体遗忘率。
%
% 输入：
%   1) ../number_data/mode*_train.mat；
%   2) ../number_data/mode*_test_normal.mat；
%   3) ../number_data/mode*_test_fault.mat；
%   4) ../SLSSA/中的训练、统计量和KDE控制限函数。
%
% 输出目录：
%   当前文件夹/results/
%
% 输出文件：
%   slssa_forgetting_results.json（绘图直接读取的结果）；
%   slssa_forgetting_results.mat（模型历史和完整指标缓存）；
%   slssa_forgetting_summary.csv；
%   slssa_forgetting_detail.csv；
%   slssa_final_historical_backtest.csv。

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    method_dir = fullfile(repo_root, 'SLSSA');
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir, method_dir);

    fprintf('\n========== 新增方法：SLSSA遗忘率评估 ==========\n');
    data = load_number_forgetting_data(data_root);

    confidence_level = 0.99;
    seed_list = 42:46;
    n_repeats = numel(seed_list);
    n_modes = data.n_modes;
    model_histories = cell(n_repeats, n_modes);
    fdr = nan(n_repeats, n_modes, n_modes);
    far = nan(n_repeats, n_modes, n_modes);
    accuracy = nan(n_repeats, n_modes, n_modes);
    control_limits = nan(n_repeats, n_modes);
    resolved_options = [];

    for repeat = 1:n_repeats
        fprintf('\nSLSSA训练与回测：重复 %d/%d，随机种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        user_options = struct('random_seed', seed_list(repeat), ...
            'verbose', false, 'figure_visible', 'off');
        full_model = slssa_fit(data.train, user_options);
        resolved_options = full_model.options;

        for stage = 1:n_modes
            stage_model = make_stage_model(full_model, stage);
            model_histories{repeat, stage} = stage_model;

            training_scores = [];
            for mode = 1:stage
                current_scores = slssa_t2_statistic( ...
                    data.train{mode}, stage_model);
                training_scores = [training_scores, current_scores]; %#ok<AGROW>
            end
            control_limits(repeat, stage) = ...
                slssa_kde_control_limit(training_scores, confidence_level);

            for mode = 1:stage
                normal_scores = slssa_t2_statistic( ...
                    data.test_normal{mode}, stage_model);
                fault_scores = slssa_t2_statistic( ...
                    data.test_fault{mode}, stage_model);
                limit = control_limits(repeat, stage);
                normal_alarms = normal_scores > limit;
                fault_alarms = fault_scores > limit;

                far(repeat, stage, mode) = mean(normal_alarms) * 100;
                fdr(repeat, stage, mode) = mean(fault_alarms) * 100;
                accuracy(repeat, stage, mode) = ...
                    (sum(~normal_alarms) + sum(fault_alarms)) / ...
                    (numel(normal_alarms) + numel(fault_alarms)) * 100;
            end

            stage_accuracy = reshape( ...
                accuracy(repeat, stage, 1:stage), 1, []);
            fprintf('  阶段M%d：控制限=%.6g，', ...
                stage, control_limits(repeat, stage));
            fprintf('已学习工况平均准确率=%.3f%%\n', ...
                mean(stage_accuracy));
        end
    end

    [result, summary_table, detail_table, final_table] = ...
        assemble_forgetting_metrics('SLSSA', fdr, far, accuracy, ...
        control_limits, confidence_level, seed_list);
    parameters_to_remove = {'verbose', 'figure_visible', 'random_seed'};
    result.algorithm_parameters = rmfield(resolved_options, ...
        parameters_to_remove);
    result.monitoring_statistic = 'Projected Hotelling T^2';
    result.evaluation_description = [ ...
        '五工况数值仿真数据的SLSSA持续学习遗忘率评估。', ...
        '每个阶段使用当前投影模型重新计算截至该阶段全部正常训练样本', ...
        '的T^2统计量，并采用99% KDE统一控制限回测已学习工况。'];
    result.model_histories = model_histories;
    result.normalization_mu = data.mu;
    result.normalization_sigma = data.sigma;

    save_forgetting_outputs(output_dir, 'slssa', result, ...
        summary_table, detail_table, final_table);
    fprintf('SLSSA结果已保存到：%s\n', output_dir);
end

function stage_model = make_stage_model(full_model, stage)
% 从一次顺序训练结果中提取对应阶段可独立用于监测的最小模型。
    stage_statistics = full_model.epoch_statistics{stage};
    stage_model = struct();
    stage_model.method = full_model.method;
    stage_model.B = full_model.B_history{stage};
    stage_model.reference_mean = stage_statistics.mean_average;
    stage_model.reference_covariance = ...
        stage_statistics.covariance_average;
    stage_model.options = full_model.options;
end
