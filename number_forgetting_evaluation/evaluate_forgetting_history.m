function [result, summary_table, detail_table, final_table] = ...
    evaluate_forgetting_history(method_name, dictionary_histories, ...
    data, sparsity, confidence_level, seed_list)
% EVALUATE_FORGETTING_HISTORY 统一计算阶段控制限、回测指标和遗忘率。
%
% 当前文件用途：
%   对某一种方法的5阶段字典进行离线回溯评价。每个阶段训练结束后，
%   使用当前阶段字典重新访问截至该阶段的全部正常训练数据，重新计算
%   残差并以KDE估计控制限；随后回测已经学习的正常/故障测试数据，
%   计算FDR、FAR、监测准确率和IRCDL式总体遗忘率。
%
% 输入：
%   method_name         - 方法名称；
%   dictionary_histories- “重复次数 x 5阶段”的字典元胞数组；
%   data                - load_number_forgetting_data的输出；
%   sparsity            - 统一评价使用的OMP稀疏度；
%   confidence_level    - KDE控制限置信水平，本文取0.99；
%   seed_list           - 各次独立重复实验的随机种子。
%
% 输出：
%   result        - 完整数值结果结构体；
%   summary_table - 各阶段总体结果；
%   detail_table  - 各重复/阶段/工况的FDR、FAR和准确率；
%   final_table   - 第5阶段历史工况1--4的回测结果。

    n_repeats = size(dictionary_histories, 1);
    n_modes = data.n_modes;

    control_limits = nan(n_repeats, n_modes);
    fdr = nan(n_repeats, n_modes, n_modes);
    far = nan(n_repeats, n_modes, n_modes);
    accuracy = nan(n_repeats, n_modes, n_modes);
    average_accuracy = nan(n_repeats, n_modes);
    historical_accuracy = nan(n_repeats, n_modes);
    forgetting_rate = nan(n_repeats, n_modes);
    forgetting_by_mode = nan(n_repeats, n_modes, n_modes);

    for repeat = 1:n_repeats
        fprintf('\n[%s] 遗忘率评价：重复 %d/%d\n', ...
            method_name, repeat, n_repeats);

        for stage = 1:n_modes
            D = dictionary_histories{repeat, stage};
            if isempty(D)
                error('evaluate_forgetting_history:MissingDictionary', ...
                    '%s第%d次重复的第%d阶段字典为空。', ...
                    method_name, repeat, stage);
            end

            training_residuals = [];
            for mode = 1:stage
                residuals = compute_spe(D, data.train{mode}, sparsity);
                training_residuals = [training_residuals, residuals]; %#ok<AGROW>
            end
            control_limits(repeat, stage) = ...
                estimate_kde_limit(training_residuals, confidence_level);

            for mode = 1:stage
                normal_residuals = compute_spe( ...
                    D, data.test_normal{mode}, sparsity);
                fault_residuals = compute_spe( ...
                    D, data.test_fault{mode}, sparsity);
                limit = control_limits(repeat, stage);

                far(repeat, stage, mode) = ...
                    mean(normal_residuals > limit) * 100;
                fdr(repeat, stage, mode) = ...
                    mean(fault_residuals > limit) * 100;

                correct_normal = sum(normal_residuals <= limit);
                correct_fault = sum(fault_residuals > limit);
                accuracy(repeat, stage, mode) = ...
                    (correct_normal + correct_fault) / ...
                    (numel(normal_residuals) + numel(fault_residuals)) * 100;
            end

            learned_accuracy = reshape(accuracy(repeat, stage, 1:stage), 1, []);
            average_accuracy(repeat, stage) = mean(learned_accuracy);

            if stage >= 2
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

            fprintf('  阶段M%d：控制限=%.6f，已学习工况准确率=%.3f%%', ...
                stage, control_limits(repeat, stage), ...
                average_accuracy(repeat, stage));
            if stage >= 2
                fprintf('，总体遗忘率=%.3f%%', ...
                    forgetting_rate(repeat, stage));
            end
            fprintf('\n');
        end
    end

    result = struct();
    result.method = method_name;
    result.seed_list = seed_list(:)';
    result.n_repeats = n_repeats;
    result.n_modes = n_modes;
    result.sparsity = sparsity;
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
    result.dictionary_histories = dictionary_histories;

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

function residuals = compute_spe(D, Y, sparsity)
    X = forgetting_omp(D, Y, sparsity);
    reconstruction = D * X;
    residuals = sum((Y - reconstruction).^2, 1);
    residuals = residuals(isfinite(residuals));
    if isempty(residuals)
        error('evaluate_forgetting_history:NoFiniteResiduals', ...
            '残差中没有有限数值。');
    end
end

function limit = estimate_kde_limit(residuals, confidence_level)
    residuals = residuals(isfinite(residuals));
    residuals = residuals(:);
    if isempty(residuals)
        error('evaluate_forgetting_history:NoTrainingResiduals', ...
            '无法使用空残差集合计算控制限。');
    end

    try
        limit = ksdensity(residuals, confidence_level, ...
            'Function', 'icdf', 'Kernel', 'normal');
    catch
        limit = quantile(residuals, confidence_level);
    end

    if ~isfinite(limit)
        limit = quantile(residuals, confidence_level);
    end
end
