function step5_plot_forgetting_comparison_number()
% STEP5_PLOT_FORGETTING_COMPARISON_NUMBER 第5步：汇总四种方法并绘图。
%
% 当前脚本用途：
%   按EaLDL、GILDL、DMCDL、DgCDL的顺序加载前四步结果，绘制参考
%   IRCDL Fig.7形式的“已学习工况平均监测准确率”和“总体遗忘率”
%   两张独立图，并输出阶段汇总表与最终历史工况比较表。
%
% 输入：
%   当前文件夹/results/中的四个*_forgetting_results.json文件。
%   本脚本仅从JSON读取绘图与汇总所需指标，不再依赖四个方法的MAT结果。
%
% 输出目录：
%   当前文件夹/results/
%
% 输出文件：
%   number_monitoring_accuracy_comparison.png/.fig
%   number_forgetting_rate_comparison.png/.fig
%   number_forgetting_stage_comparison.csv
%   number_forgetting_final_comparison.csv
%   number_forgetting_comparison.mat

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);

    method_names = {'EaLDL', 'GILDL', 'DMCDL', 'DgCDL'};
    prefixes = {'ealdl', 'gildl', 'dmcdl', 'dgcdl'};
    n_methods = numel(method_names);
    all_results = cell(n_methods, 1);

    fprintf('\n========== 第5步：汇总遗忘率结果并绘图 ==========\n');
    for method = 1:n_methods
        result_path = fullfile(output_dir, ...
            sprintf('%s_forgetting_results.json', prefixes{method}));
        if ~isfile(result_path)
            error('step5_plot_forgetting_comparison_number:MissingResult', ...
                '缺少结果文件：%s', result_path);
        end
        all_results{method} = read_forgetting_json(result_path);
    end

    colors = lines(n_methods);
    markers = {'o', 's', '^', 'd'};
    fig_accuracy = figure('Visible', 'on', 'Color', 'w', ...
        'Position', [80, 120, 800, 600]);
    hold on;
    for method = 1:n_methods
        current = all_results{method};
        errorbar(1:5, current.average_accuracy_mean, ...
            current.average_accuracy_std, ...
            'Color', colors(method, :), 'LineWidth', 2, ...
            'Marker', markers{method}, 'MarkerSize', 8, ...
            'MarkerFaceColor', colors(method, :), ...
            'CapSize', 6, 'DisplayName', method_names{method});
    end
    hold off;
    grid on;
    box on;
    xlim([0.8, 5.2]);
    xticks(1:5);
    xticklabels({'M1', 'M2', 'M3', 'M4', 'M5'});
    xlabel('Training Phase', 'FontName', 'Times New Roman');
    ylabel('Average Monitoring Accuracy (%)', ...
        'FontName', 'Times New Roman');
    % title('Average Monitoring Accuracy', ...
    %     'FontName', 'Times New Roman', 'FontWeight', 'bold');
    legend('Location', 'best', 'FontName', 'Times New Roman');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 18);
    savefig(fig_accuracy, fullfile(output_dir, ...
        'number_monitoring_accuracy_comparison.fig'));
    exportgraphics(fig_accuracy, fullfile(output_dir, ...
        'number_monitoring_accuracy_comparison.png'), 'Resolution', 600);
    figure(fig_accuracy);
    drawnow;

    fig_forgetting = figure('Visible', 'on', 'Color', 'w', ...
        'Position', [920, 120, 800, 600]);
    hold on;
    for method = 1:n_methods
        current = all_results{method};
        errorbar(2:5, current.forgetting_rate_mean(2:5), ...
            current.forgetting_rate_std(2:5), ...
            'Color', colors(method, :), 'LineWidth', 2, ...
            'Marker', markers{method}, 'MarkerSize', 8, ...
            'MarkerFaceColor', colors(method, :), ...
            'CapSize', 6, 'DisplayName', method_names{method});
    end
    hold off;
    grid on;
    box on;
    xlim([1.8, 5.2]);
    xticks(2:5);
    xticklabels({'M2', 'M3', 'M4', 'M5'});
    xlabel('Training Phase', 'FontName', 'Times New Roman');
    ylabel('Average Forgetting Rate (%)', ...
        'FontName', 'Times New Roman');
    % title('Average Forgetting Rate', ...
    %     'FontName', 'Times New Roman', 'FontWeight', 'bold');
    legend('Location', 'best', 'FontName', 'Times New Roman');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 18);
    savefig(fig_forgetting, fullfile(output_dir, ...
        'number_forgetting_rate_comparison.fig'));
    exportgraphics(fig_forgetting, fullfile(output_dir, ...
        'number_forgetting_rate_comparison.png'), 'Resolution', 600);
    figure(fig_forgetting);
    drawnow;

    method_column = strings(n_methods * 5, 1);
    stage_column = zeros(n_methods * 5, 1);
    accuracy_mean_column = zeros(n_methods * 5, 1);
    accuracy_std_column = zeros(n_methods * 5, 1);
    forgetting_mean_column = nan(n_methods * 5, 1);
    forgetting_std_column = nan(n_methods * 5, 1);
    row = 0;
    for method = 1:n_methods
        current = all_results{method};
        for stage = 1:5
            row = row + 1;
            method_column(row) = method_names{method};
            stage_column(row) = stage;
            accuracy_mean_column(row) = current.average_accuracy_mean(stage);
            accuracy_std_column(row) = current.average_accuracy_std(stage);
            forgetting_mean_column(row) = current.forgetting_rate_mean(stage);
            forgetting_std_column(row) = current.forgetting_rate_std(stage);
        end
    end
    stage_table = table(method_column, stage_column, ...
        accuracy_mean_column, accuracy_std_column, ...
        forgetting_mean_column, forgetting_std_column, ...
        'VariableNames', {'Method', 'Stage', 'AverageAccuracyMean_pct', ...
        'AverageAccuracyStd_pct', 'ForgettingRateMean_pct', ...
        'ForgettingRateStd_pct'});
    writetable(stage_table, fullfile(output_dir, ...
        'number_forgetting_stage_comparison.csv'));

    final_forgetting_mean = zeros(n_methods, 1);
    final_forgetting_std = zeros(n_methods, 1);
    final_historical_fdr = zeros(n_methods, 1);
    final_historical_far = zeros(n_methods, 1);
    final_historical_accuracy = zeros(n_methods, 1);
    for method = 1:n_methods
        current = all_results{method};
        final_forgetting_mean(method) = current.forgetting_rate_mean(5);
        final_forgetting_std(method) = current.forgetting_rate_std(5);
        historical_rows = current.final_historical_backtest;
        fdr_values = extract_numeric_field(historical_rows, 'FDRMean_pct');
        far_values = extract_numeric_field(historical_rows, 'FARMean_pct');
        accuracy_values = extract_numeric_field(historical_rows, ...
            'AccuracyMean_pct');
        final_historical_fdr(method) = mean(fdr_values, 'omitnan');
        final_historical_far(method) = mean(far_values, 'omitnan');
        final_historical_accuracy(method) = ...
            mean(accuracy_values, 'omitnan');
    end
    final_table = table(string(method_names(:)), ...
        final_forgetting_mean, final_forgetting_std, ...
        final_historical_fdr, final_historical_far, ...
        final_historical_accuracy, ...
        'VariableNames', {'Method', 'FinalForgettingMean_pct', ...
        'FinalForgettingStd_pct', 'HistoricalFDRMean_pct', ...
        'HistoricalFARMean_pct', 'HistoricalAccuracyMean_pct'});
    writetable(final_table, fullfile(output_dir, ...
        'number_forgetting_final_comparison.csv'));

    save(fullfile(output_dir, 'number_forgetting_comparison.mat'), ...
        'all_results', 'stage_table', 'final_table');
    fprintf('四种方法的汇总结果已保存到：%s\n', output_dir);
end

function result = read_forgetting_json(json_path)
% READ_FORGETTING_JSON 从UTF-8 JSON中提取绘图和汇总所需的数值字段。
    file_id = fopen(json_path, 'r', 'n', 'UTF-8');
    if file_id == -1
        error('step5_plot_forgetting_comparison_number:OpenFailed', ...
            '无法打开JSON结果文件：%s', json_path);
    end
    file_cleaner = onCleanup(@() fclose(file_id)); %#ok<NASGU>
    json_text = fread(file_id, Inf, '*char')';
    decoded = jsondecode(json_text);

    required_fields = {'stage_summary', 'final_historical_backtest'};
    for field_index = 1:numel(required_fields)
        if ~isfield(decoded, required_fields{field_index})
            error('step5_plot_forgetting_comparison_number:InvalidJSON', ...
                'JSON文件缺少字段“%s”：%s', ...
                required_fields{field_index}, json_path);
        end
    end

    stage_rows = decoded.stage_summary;
    result.average_accuracy_mean = extract_numeric_field(stage_rows, ...
        'AverageAccuracyMean_pct')';
    result.average_accuracy_std = extract_numeric_field(stage_rows, ...
        'AverageAccuracyStd_pct')';
    result.forgetting_rate_mean = extract_numeric_field(stage_rows, ...
        'ForgettingRateMean_pct')';
    result.forgetting_rate_std = extract_numeric_field(stage_rows, ...
        'ForgettingRateStd_pct')';
    result.final_historical_backtest = decoded.final_historical_backtest;
end

function values = extract_numeric_field(struct_rows, field_name)
% EXTRACT_NUMERIC_FIELD 将JSON中的数值/null字段统一转换为数值列向量。
    values = nan(numel(struct_rows), 1);
    for row_index = 1:numel(struct_rows)
        if ~isfield(struct_rows(row_index), field_name)
            error('step5_plot_forgetting_comparison_number:InvalidJSON', ...
                'JSON记录缺少字段“%s”。', field_name);
        end
        current_value = struct_rows(row_index).(field_name);
        if ~isempty(current_value)
            values(row_index) = current_value;
        end
    end
end
