function plot_number_parameter_sensitivity_from_json(json_path)
% PLOT_NUMBER_PARAMETER_SENSITIVITY_FROM_JSON 从JSON生成敏感性分析图。
%
% 当前脚本用途：
%   只读取参数敏感性实验JSON中的历史工况FDR/FAR均值，不绘制误差棒。
%   分别针对lambda、K、s、AAR阈值rho和PSP阈值eta生成五张双纵轴图。
%   每张图的左轴为FDR、右轴为FAR，横轴采用相应参数的真实取值，且不绘制
%   误差棒。当前脚本不加载MAT文件、不重新训练字典，也不访问原始数据。
%
% 输入：
%   json_path - 可选，参数敏感性JSON的绝对或相对路径。省略时读取：
%               当前文件夹/results/number_parameter_sensitivity_results.json
%
% 输出目录：
%   与输入JSON相同的目录。
%
% 输出文件：
%   number_parameter_sensitivity_fdr_far_lambda.fig/.png
%   number_parameter_sensitivity_fdr_far_K.fig/.png
%   number_parameter_sensitivity_fdr_far_s.fig/.png
%   number_parameter_sensitivity_fdr_far_rho.fig/.png
%   number_parameter_sensitivity_fdr_far_eta.fig/.png
%
% PNG输出分辨率：600 DPI。

    this_dir = fileparts(mfilename('fullpath'));
    if nargin < 1 || strlength(string(json_path)) == 0
        json_path = fullfile(this_dir, 'results', ...
            'number_parameter_sensitivity_results.json');
    end
    json_path = char(string(json_path));
    if ~isfile(json_path)
        error('plot_number_parameter_sensitivity_from_json:MissingJSON', ...
            '找不到参数敏感性JSON：%s', json_path);
    end
    output_dir = fileparts(json_path);
    result = read_utf8_json(json_path);
    if ~isfield(result, 'parameter_groups') || isempty(result.parameter_groups)
        error('plot_number_parameter_sensitivity_from_json:InvalidJSON', ...
            'JSON中没有parameter_groups结果。');
    end
    if isfield(result, 'status') && ~strcmp(result.status, 'complete')
        warning('plot_number_parameter_sensitivity_from_json:PartialJSON', ...
            'JSON状态为%s，当前绘图可能只包含部分实验结果。', result.status);
    end

    groups = result.parameter_groups;
    plot_fdr_far_figures(groups, output_dir);

    fprintf('参数敏感性图已由JSON生成：%s\n', output_dir);
end

function plot_fdr_far_figures(groups, output_dir)
% PLOT_FDR_FAR_FIGURES 为每个参数生成一张FDR/FAR双纵轴图。
    for group_index = 1:numel(groups)
        figure_position = [100 + 45 * (group_index - 1), ...
            80 + 35 * (group_index - 1), 550,300];
        plot_parameter_dual_axis_figure(groups(group_index), output_dir, ...
            figure_position);
    end
end

function fig = plot_parameter_dual_axis_figure(group, output_dir, figure_position)
% PLOT_PARAMETER_DUAL_AXIS_FIGURE 绘制单个参数的FDR/FAR双纵轴图。
    points = valid_points(group.points);
    point_values = extract_point_values(points);
    fdr_values = extract_summary_values(points, 'historical_fdr_mean_pct');
    far_values = extract_summary_values(points, 'historical_far_mean_pct');
    fdr_color = [0.0000, 0.4470, 0.7410];
    far_color = [0.8500, 0.3250, 0.0980];

    fig = figure('Visible', 'on', 'Color', 'w', ...
        'Position', figure_position);
    ax = axes(fig, 'Units', 'normalized', ...
        'Position', [0.14, 0.15, 0.72, 0.79]);

    yyaxis(ax, 'left');
    fdr_line = plot(ax, point_values, fdr_values, '-o', ...
        'LineWidth', 2.4, 'MarkerSize', 9, 'Color', fdr_color, ...
        'MarkerFaceColor', fdr_color);
    ylabel(ax, 'FDR (%)', 'FontName', 'Times New Roman');
    ylim(ax, metric_limits(fdr_values));

    yyaxis(ax, 'right');
    far_line = plot(ax, point_values, far_values, '-s', ...
        'LineWidth', 2.4, 'MarkerSize', 9, 'Color', far_color, ...
        'MarkerFaceColor', far_color);
    ylabel(ax, 'FAR (%)', 'FontName', 'Times New Roman');
    ylim(ax, metric_limits(far_values));

    yyaxis(ax, 'left');
    xline(ax, group.default_value, 'k--', 'LineWidth', 1.2, ...
        'HandleVisibility', 'off');
    format_parameter_x_axis(ax, point_values, group);
    % xlabel(ax, parameter_tex_label(group), 'FontName', 'Times New Roman', ...
    %     'Interpreter', 'tex');
    grid(ax, 'on');
    box(ax, 'on');
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 16, ...
        'TickLabelInterpreter', 'tex');
    ax.YAxis(1).Color = fdr_color;
    ax.YAxis(2).Color = far_color;
    legend(ax, [fdr_line, far_line], {'FDR', 'FAR'}, ...
        'Location', 'best', 'FontName', 'Times New Roman');

    figure(fig);
    drawnow;
    file_stem = ['number_parameter_sensitivity_fdr_far_', ...
        parameter_file_suffix(group)];
    savefig(fig, fullfile(output_dir, [file_stem, '.fig']));
    exportgraphics(fig, fullfile(output_dir, [file_stem, '.png']), ...
        'Resolution', 600, 'BackgroundColor', 'white');
end

function label = parameter_tex_label(group)
% PARAMETER_TEX_LABEL 返回各参数的TeX坐标轴标签。
    switch group.parameter_name
        case 'lambda'
            label = '\lambda';
        case 'dictionary_size'
            label = 'K';
        case 'sparsity'
            label = 's';
        case 'aar_threshold'
            label = '\rho';
        case 'psp_threshold'
            label = '\eta';
        otherwise
            label = group.display_name;
    end
end

function suffix = parameter_file_suffix(group)
% PARAMETER_FILE_SUFFIX 返回各参数对应的输出文件名后缀。
    switch group.parameter_name
        case 'lambda'
            suffix = 'lambda';
        case 'dictionary_size'
            suffix = 'K';
        case 'sparsity'
            suffix = 's';
        case 'aar_threshold'
            suffix = 'rho';
        case 'psp_threshold'
            suffix = 'eta';
        otherwise
            suffix = regexprep(group.parameter_name, '[^A-Za-z0-9_]', '_');
    end
end

function format_parameter_x_axis(ax, values, group)
% FORMAT_PARAMETER_X_AXIS 根据参数定义设置真实横坐标及刻度。
    if isfield(group, 'x_scale') && strcmpi(group.x_scale, 'log')
        if any(values <= 0)
            error('plot_number_parameter_sensitivity_from_json:InvalidLogAxis', ...
                '参数%s的对数横坐标包含非正数。', group.parameter_name);
        end
        set(ax, 'XScale', 'log');
        logarithmic_span = log10(max(values)) - log10(min(values));
        padding = max(0.04 * logarithmic_span, 0.04);
        xlim(ax, 10 .^ [log10(min(values)) - padding, ...
            log10(max(values)) + padding]);
    else
        span = max(values) - min(values);
        if span < eps
            span = max(abs(values(1)) * 0.05, 0.1);
        end
        xlim(ax, [min(values) - 0.05 * span, max(values) + 0.05 * span]);
    end
    xticks(ax, values);
    xticklabels(ax, arrayfun(@(value) sprintf('%.3g', value), values, ...
        'UniformOutput', false));
end

function limits = metric_limits(values)
% METRIC_LIMITS 根据同一指标的全部参数结果生成统一纵坐标范围。
    finite_values = values(isfinite(values));
    if isempty(finite_values)
        limits = [0, 1];
        return;
    end
    limits = [min(finite_values), max(finite_values)];
    span = diff(limits);
    if span < eps
        span = max(abs(limits(1)) * 0.05, 0.1);
    end
    lower_limit = max(0, limits(1) - 0.10 * span);
    upper_limit = limits(2) + 0.15 * span;
    limits = [lower_limit, upper_limit];
end

function result = read_utf8_json(json_path)
% READ_UTF8_JSON 读取UTF-8 JSON。
    file_id = fopen(json_path, 'r', 'n', 'UTF-8');
    if file_id == -1
        error('plot_number_parameter_sensitivity_from_json:OpenFailed', ...
            '无法打开JSON：%s', json_path);
    end
    cleaner = onCleanup(@() fclose(file_id));
    json_text = fread(file_id, Inf, '*char')';
    result = jsondecode(json_text);
end

function points = valid_points(points)
% VALID_POINTS 移除尚未完成的JSON检查点占位记录。
    keep = false(numel(points), 1);
    for index = 1:numel(points)
        if ~isfield(points(index), 'summary')
            continue;
        end
        if isempty(points(index).summary)
            continue;
        end
        keep(index) = isfield(points(index).summary, 'historical_fdr_mean_pct');
    end
    points = points(keep);
    if isempty(points)
        error('plot_number_parameter_sensitivity_from_json:NoValidPoints', ...
            '某个参数组中没有已完成的实验点。');
    end
end

function values = extract_point_values(points)
% EXTRACT_POINT_VALUES 提取参数横坐标。
    values = zeros(1, numel(points));
    for index = 1:numel(points)
        values(index) = points(index).parameter_value;
    end
end

function values = extract_summary_values(points, field_name)
% EXTRACT_SUMMARY_VALUES 提取参数点的汇总指标。
    values = nan(1, numel(points));
    for index = 1:numel(points)
        if ~isfield(points(index).summary, field_name)
            error('plot_number_parameter_sensitivity_from_json:MissingField', ...
                'JSON汇总结果缺少字段：%s', field_name);
        end
        values(index) = points(index).summary.(field_name);
    end
end

