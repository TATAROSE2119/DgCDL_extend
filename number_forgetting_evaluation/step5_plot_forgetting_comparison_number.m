function step5_plot_forgetting_comparison_number()
% STEP5_PLOT_FORGETTING_COMPARISON_NUMBER 汇总七种方法并绘图。
%
% 当前脚本用途：
%   按EaLDL、GILDL、DMCDL、DgCDL、MNSDiPCA、SLSSA和
%   AE-NPSK (Joint)的顺序加载七种方法结果，绘制“已学习工况平均监测准确率”和
%   “总体遗忘率”两张独立图，并输出汇总表。
%
% 输入：
%   当前文件夹/results/中的七个*_forgetting_results.json文件。脚本先
%   将绘图字段写入number_forgetting_plot_data.json，再只读取该汇总
%   JSON绘图，不依赖各方法的MAT结果。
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
%   number_forgetting_plot_data.json

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);

    method_names = {'EaLDL', 'GILDL', 'DMCDL', 'DgCDL', ...
        'MNSDiPCA', 'SLSSA', 'AE-NPSK (Joint)'};
    prefixes = {'ealdl', 'gildl', 'dmcdl', 'dgcdl', ...
        'mnsdipca', 'slssa', 'aenpsk'};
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

    plot_json_path = fullfile(output_dir, ...
        'number_forgetting_plot_data.json');
    write_plot_data_json(plot_json_path, method_names, prefixes, all_results);
    all_results = read_plot_data_json(plot_json_path, method_names);

    colors = lines(n_methods);
    markers = {'o', 's', '^', 'd', 'v', 'p', 'h'};
    fig_accuracy = figure('Visible', 'on', 'Color', 'w', ...
        'Position', [80, 120, 800, 600]);
    hold on;
    for method = 1:n_methods
        current = all_results{method};
        plot(1:5, current.average_accuracy_mean, ...
            'Color', colors(method, :), 'LineWidth', 2, ...
            'Marker', markers{method}, 'MarkerSize', 8, ...
            'MarkerFaceColor', colors(method, :), ...
            'DisplayName', method_names{method});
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
    lower_position = [0.14, 0.12, 0.82, 0.30];
    upper_position = [0.14, 0.47, 0.82, 0.49];
    lower_axes = axes(fig_forgetting, 'Position', lower_position);
    upper_axes = axes(fig_forgetting, 'Position', upper_position);
    hold(lower_axes, 'on');
    hold(upper_axes, 'on');
    upper_handles = gobjects(n_methods, 1);
    for method = 1:n_methods
        current = all_results{method};
        values = current.forgetting_rate_mean(2:5);
        plot(lower_axes, 2:5, values, ...
            'Color', colors(method, :), 'LineWidth', 2, ...
            'Marker', markers{method}, 'MarkerSize', 8, ...
            'MarkerFaceColor', colors(method, :), ...
            'HandleVisibility', 'off');
        upper_handles(method) = plot(upper_axes, 2:5, values, ...
            'Color', colors(method, :), 'LineWidth', 2, ...
            'Marker', markers{method}, 'MarkerSize', 8, ...
            'MarkerFaceColor', colors(method, :), ...
            'DisplayName', method_names{method});
    end
    hold(lower_axes, 'off');
    hold(upper_axes, 'off');

    set(lower_axes, 'XLim', [1.8, 5.2], 'YLim', [0, 0.5], ...
        'XTick', 2:5, 'XTickLabel', {'M2', 'M3', 'M4', 'M5'}, ...
        'YTick', 0:0.1:0.5, 'FontName', 'Times New Roman', ...
        'FontSize', 18, 'Box', 'on');
    set(upper_axes, 'XLim', [1.8, 5.2], 'YLim', [0.5, 12], ...
        'XTick', 2:5, 'XTickLabel', {}, ...
        'YTick', [0.5, 2, 4, 6, 8, 10, 12], ...
        'FontName', 'Times New Roman', 'FontSize', 18, 'Box', 'on');
    grid(lower_axes, 'on');
    grid(upper_axes, 'on');
    linkaxes([lower_axes, upper_axes], 'x');
    xlabel(lower_axes, 'Training Phase', 'FontName', 'Times New Roman');
    label_axes = axes(fig_forgetting, 'Position', [0, 0, 1, 1], ...
        'Visible', 'off', 'HitTest', 'off');
    text(label_axes, 0.025, 0.54, 'Average Forgetting Rate (%)', ...
        'Units', 'normalized', 'Rotation', 90, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontName', 'Times New Roman', 'FontSize', 18, ...
        'Clipping', 'off');
    legend(upper_axes, upper_handles, method_names, ...
        'Location', 'northeast', 'FontName', 'Times New Roman');

    % 在上下坐标轴接合处绘制断轴符号，表示0--0.5区间被单独放大。
    break_y = 0.445;
    break_dx = 0.009;
    break_dy = 0.010;
    for offset = [-0.008, 0.008]
        annotation(fig_forgetting, 'line', ...
            [lower_position(1) - break_dx, lower_position(1) + break_dx], ...
            [break_y + offset - break_dy, break_y + offset + break_dy], ...
            'Color', 'k', 'LineWidth', 1.2);
        right_x = lower_position(1) + lower_position(3);
        annotation(fig_forgetting, 'line', ...
            [right_x - break_dx, right_x + break_dx], ...
            [break_y + offset - break_dy, break_y + offset + break_dy], ...
            'Color', 'k', 'LineWidth', 1.2);
    end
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
    fprintf('七种方法的汇总结果已保存到：%s\n', output_dir);
end

function write_plot_data_json(json_path, method_names, prefixes, all_results)
% WRITE_PLOT_DATA_JSON 生成七方法绘图专用JSON，不改写各方法原始JSON。
    n_methods = numel(method_names);
    method_entries = repmat(struct( ...
        'name', '', ...
        'prefix', '', ...
        'average_accuracy_mean_pct', [], ...
        'average_accuracy_std_pct', [], ...
        'forgetting_rate_mean_pct', [], ...
        'forgetting_rate_std_pct', [], ...
        'final_historical_backtest', []), n_methods, 1);
    for method = 1:n_methods
        current = all_results{method};
        method_entries(method).name = method_names{method};
        method_entries(method).prefix = prefixes{method};
        method_entries(method).average_accuracy_mean_pct = ...
            current.average_accuracy_mean;
        method_entries(method).average_accuracy_std_pct = ...
            current.average_accuracy_std;
        method_entries(method).forgetting_rate_mean_pct = ...
            current.forgetting_rate_mean;
        method_entries(method).forgetting_rate_std_pct = ...
            current.forgetting_rate_std;
        method_entries(method).final_historical_backtest = ...
            current.final_historical_backtest;
    end
    plot_data = struct();
    plot_data.dataset = 'number_data five sequential modes';
    plot_data.metric_definition = [ ...
        'Average accuracy over learned modes and nonnegative ', ...
        'peak-to-current average forgetting rate.'];
    plot_data.method_order = method_names;
    plot_data.methods = method_entries;

    file_id = fopen(json_path, 'w', 'n', 'UTF-8');
    if file_id == -1
        error('step5_plot_forgetting_comparison_number:WriteFailed', ...
            '无法写入绘图JSON：%s', json_path);
    end
    cleaner = onCleanup(@() fclose(file_id));
    fwrite(file_id, jsonencode(plot_data, 'PrettyPrint', true), 'char');
    clear cleaner;
end

function all_results = read_plot_data_json(json_path, expected_names)
% READ_PLOT_DATA_JSON 重新读取汇总JSON，确保图确实由该JSON生成。
    file_id = fopen(json_path, 'r', 'n', 'UTF-8');
    if file_id == -1
        error('step5_plot_forgetting_comparison_number:OpenFailed', ...
            '无法打开绘图JSON：%s', json_path);
    end
    cleaner = onCleanup(@() fclose(file_id));
    decoded = jsondecode(fread(file_id, Inf, '*char')');
    clear cleaner;
    if ~isfield(decoded, 'methods') || ...
            numel(decoded.methods) ~= numel(expected_names)
        error('step5_plot_forgetting_comparison_number:InvalidPlotJSON', ...
            '绘图JSON的方法数量不正确：%s', json_path);
    end

    all_results = cell(numel(expected_names), 1);
    for method = 1:numel(expected_names)
        entry = decoded.methods(method);
        if ~strcmp(entry.name, expected_names{method})
            error('step5_plot_forgetting_comparison_number:MethodOrder', ...
                '绘图JSON第%d个方法应为%s。', method, expected_names{method});
        end
        current = struct();
        current.average_accuracy_mean = ...
            double(entry.average_accuracy_mean_pct(:))';
        current.average_accuracy_std = ...
            double(entry.average_accuracy_std_pct(:))';
        current.forgetting_rate_mean = ...
            double(entry.forgetting_rate_mean_pct(:))';
        current.forgetting_rate_std = ...
            double(entry.forgetting_rate_std_pct(:))';
        current.final_historical_backtest = ...
            entry.final_historical_backtest;
        all_results{method} = current;
    end
end

function result = read_forgetting_json(json_path)
% READ_FORGETTING_JSON 从UTF-8 JSON中提取绘图和汇总所需的数值字段。
    file_id = fopen(json_path, 'r', 'n', 'UTF-8');
    if file_id == -1
        error('step5_plot_forgetting_comparison_number:OpenFailed', ...
            '无法打开JSON结果文件：%s', json_path);
    end
    file_cleaner = onCleanup(@() fclose(file_id));
    json_text = fread(file_id, Inf, '*char')';
    decoded = jsondecode(json_text);
    clear file_cleaner;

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
