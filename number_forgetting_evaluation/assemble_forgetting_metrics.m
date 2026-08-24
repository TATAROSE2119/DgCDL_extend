function [result, summary_table, detail_table, final_table] = ...
    assemble_forgetting_metrics(method_name, fdr, far, accuracy, ...
    control_limits, confidence_level, seed_list)
% ASSEMBLE_FORGETTING_METRICS 将阶段监测结果统一汇总为遗忘率结果。
%
% 当前文件用途：
%   供非字典类监测方法使用。在各方法采用自身原生统计量完成阶段
%   回测后，本函数按照与原四种字典方法完全相同的定义计算平均监测
%   准确率、逐工况遗忘量和总体遗忘率，并生成统一的结果表。
%
% 输入：
%   fdr、far、accuracy - “重复次数 x 学习阶段 x 被测工况”数组；
%   control_limits     - “重复次数 x 学习阶段”控制限数组；
%   confidence_level   - 控制限置信水平；
%   seed_list          - 独立重复实验的随机种子。
%
% 输出：
%   result、summary_table、detail_table、final_table，字段结构与现有
%   遗忘率JSON使用的结构一致。

    n_repeats = size(accuracy, 1);
    n_modes = size(accuracy, 2);
    if ~isequal(size(fdr), size(accuracy)) || ...
            ~isequal(size(far), size(accuracy))
        error('assemble_forgetting_metrics:MetricSizeMismatch', ...
            'FDR、FAR和accuracy数组尺寸必须一致。');
    end
    if ~isequal(size(control_limits), [n_repeats, n_modes])
        error('assemble_forgetting_metrics:LimitSizeMismatch', ...
            'control_limits尺寸必须为“重复次数 x 工况数”。');
    end
    if numel(seed_list) ~= n_repeats
        error('assemble_forgetting_metrics:SeedCountMismatch', ...
            '随机种子数量必须与重复次数一致。');
    end

    average_accuracy = nan(n_repeats, n_modes);
    historical_accuracy = nan(n_repeats, n_modes);
    forgetting_rate = nan(n_repeats, n_modes);
    forgetting_by_mode = nan(n_repeats, n_modes, n_modes);

    for repeat = 1:n_repeats
        for stage = 1:n_modes
            learned_accuracy = reshape( ...
                accuracy(repeat, stage, 1:stage), 1, []);
            average_accuracy(repeat, stage) = mean(learned_accuracy);
            if stage < 2
                continue;
            end

            historical_accuracy(repeat, stage) = ...
                mean(learned_accuracy(1:stage-1));
            mode_forgetting = zeros(1, stage - 1);
            for mode = 1:stage-1
                previous_values = reshape( ...
                    accuracy(repeat, mode:stage-1, mode), 1, []);
                current_value = accuracy(repeat, stage, mode);
                mode_forgetting(mode) = max(0, ...
                    max(previous_values) - current_value);
                forgetting_by_mode(repeat, stage, mode) = ...
                    mode_forgetting(mode);
            end
            forgetting_rate(repeat, stage) = mean(mode_forgetting);
        end
    end

    result = struct();
    result.method = method_name;
    result.seed_list = seed_list(:)';
    result.n_repeats = n_repeats;
    result.n_modes = n_modes;
    result.confidence_level = confidence_level;
    result.control_limits = control_limits;
    result.FDR = fdr;
    result.FAR = far;
    result.accuracy = accuracy;
    result.average_accuracy = average_accuracy;
    result.historical_accuracy = historical_accuracy;
    result.forgetting_by_mode = forgetting_by_mode;
    result.forgetting_rate = forgetting_rate;
    result.average_accuracy_mean = mean(average_accuracy, 1, 'omitnan');
    result.average_accuracy_std = std(average_accuracy, 0, 1, 'omitnan');
    result.forgetting_rate_mean = mean(forgetting_rate, 1, 'omitnan');
    result.forgetting_rate_std = std(forgetting_rate, 0, 1, 'omitnan');

    stages = (1:n_modes)';
    summary_table = table(stages, ...
        result.average_accuracy_mean(:), ...
        result.average_accuracy_std(:), ...
        result.forgetting_rate_mean(:), ...
        result.forgetting_rate_std(:), ...
        'VariableNames', {'Stage', 'AverageAccuracyMean_pct', ...
        'AverageAccuracyStd_pct', 'ForgettingRateMean_pct', ...
        'ForgettingRateStd_pct'});

    detail_rows = n_repeats * n_modes * (n_modes + 1) / 2;
    repeat_column = zeros(detail_rows, 1);
    seed_column = zeros(detail_rows, 1);
    stage_column = zeros(detail_rows, 1);
    mode_column = zeros(detail_rows, 1);
    limit_column = zeros(detail_rows, 1);
    fdr_column = zeros(detail_rows, 1);
    far_column = zeros(detail_rows, 1);
    accuracy_column = zeros(detail_rows, 1);
    forgetting_column = nan(detail_rows, 1);

    row = 0;
    for repeat = 1:n_repeats
        for stage = 1:n_modes
            for mode = 1:stage
                row = row + 1;
                repeat_column(row) = repeat;
                seed_column(row) = seed_list(repeat);
                stage_column(row) = stage;
                mode_column(row) = mode;
                limit_column(row) = control_limits(repeat, stage);
                fdr_column(row) = fdr(repeat, stage, mode);
                far_column(row) = far(repeat, stage, mode);
                accuracy_column(row) = accuracy(repeat, stage, mode);
                forgetting_column(row) = ...
                    forgetting_by_mode(repeat, stage, mode);
            end
        end
    end

    detail_table = table(repeat_column, seed_column, stage_column, ...
        mode_column, limit_column, fdr_column, far_column, ...
        accuracy_column, forgetting_column, ...
        'VariableNames', {'Repeat', 'Seed', 'Stage', 'EvaluatedMode', ...
        'ControlLimit', 'FDR_pct', 'FAR_pct', 'Accuracy_pct', ...
        'Forgetting_pct'});

    final_modes = (1:n_modes-1)';
    final_fdr_mean = nan(n_modes-1, 1);
    final_fdr_std = nan(n_modes-1, 1);
    final_far_mean = nan(n_modes-1, 1);
    final_far_std = nan(n_modes-1, 1);
    final_accuracy_mean = nan(n_modes-1, 1);
    final_forgetting_mean = nan(n_modes-1, 1);
    for mode = 1:n_modes-1
        final_fdr_mean(mode) = mean(fdr(:, n_modes, mode), 'omitnan');
        final_fdr_std(mode) = std(fdr(:, n_modes, mode), 0, 'omitnan');
        final_far_mean(mode) = mean(far(:, n_modes, mode), 'omitnan');
        final_far_std(mode) = std(far(:, n_modes, mode), 0, 'omitnan');
        final_accuracy_mean(mode) = ...
            mean(accuracy(:, n_modes, mode), 'omitnan');
        final_forgetting_mean(mode) = ...
            mean(forgetting_by_mode(:, n_modes, mode), 'omitnan');
    end
    final_table = table(final_modes, final_fdr_mean, final_fdr_std, ...
        final_far_mean, final_far_std, final_accuracy_mean, ...
        final_forgetting_mean, ...
        'VariableNames', {'HistoricalMode', 'FDRMean_pct', 'FDRStd_pct', ...
        'FARMean_pct', 'FARStd_pct', 'AccuracyMean_pct', ...
        'ForgettingMean_pct'});
end
