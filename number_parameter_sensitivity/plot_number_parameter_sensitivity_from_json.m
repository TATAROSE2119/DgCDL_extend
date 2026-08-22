function plot_number_parameter_sensitivity_from_json(json_path)
% PLOT_NUMBER_PARAMETER_SENSITIVITY_FROM_JSON 从JSON生成敏感性分析图。
%
% 当前脚本用途：
%   只读取参数敏感性实验JSON中的历史工况FDR/FAR汇总指标，并为
%   lambda、K、s、AAR阈值rho和PSP阈值eta分别生成独立图形。每个
%   FIG文件只包含一个坐标图。当前脚本不加载MAT文件、不重新训练字典，
%   也不访问原始数值数据；修改JSON后重新运行即可更新FIG和PNG。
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
% PLOT_FDR_FAR_FIGURES 每个参数生成一个独立FDR/FAR双纵轴图。
    for group_index = 1:numel(groups)
        group = groups(group_index);
        points = valid_points(group.points);
        x = extract_point_values(points);
        fdr_mean = extract_summary_values(points, 'historical_fdr_mean_pct');
        fdr_std = extract_summary_values(points, 'historical_fdr_std_pct');
        far_mean = extract_summary_values(points, 'historical_far_mean_pct');
        far_std = extract_summary_values(points, 'historical_far_std_pct');
        [fdr_lower, fdr_upper] = bounded_errors( ...
            fdr_mean, fdr_std, 0, 100);
        [far_lower, far_upper] = bounded_errors( ...
            far_mean, far_std, 0, 100);

        fig = figure('Visible', 'on', 'Color', 'w', ...
            'Position', [120 + 25 * group_index, ...
            100 + 20 * group_index, 900, 650]);
        % Reserve explicit margins for labels on both sides of yyaxis.
        ax = axes(fig, 'Units', 'normalized', ...
            'Position', [0.14, 0.13, 0.72, 0.82], ...
            'PositionConstraint', 'innerposition');
        yyaxis(ax, 'left');
        p_fdr = errorbar(ax, x, fdr_mean, fdr_lower, fdr_upper, '-o', ...
            'LineWidth', 2.5, 'MarkerSize', 10, 'CapSize', 6, ...
            'MarkerFaceColor', [0.00, 0.45, 0.74], 'DisplayName', 'FDR');
        fdr_label = ylabel(ax, 'FDR(%)');
        yyaxis(ax, 'right');
        p_far = errorbar(ax, x, far_mean, far_lower, far_upper, '-s', ...
            'LineWidth', 2.5, 'MarkerSize', 10, 'CapSize', 6, ...
            'MarkerFaceColor', [0.85, 0.33, 0.10], 'DisplayName', 'FAR');
        far_label = ylabel(ax, 'FAR(%)');
        hold(ax, 'on');
        add_default_line(ax, group.default_value);
        hold(ax, 'off');
        format_parameter_axes(ax, group, x);
        position_y_axis_labels(fdr_label, far_label);
        add_y_axis_headroom(ax);
        % title(ax, ['Historical-Mode FDR and FAR: ', ...
        %     parameter_title(group)], 'Interpreter', 'tex', ...
        %     'FontWeight', 'bold');
        legend(ax, [p_fdr, p_far], {'FDR', 'FAR'}, ...
            'Location', 'northwest', 'FontName', 'Times New Roman');

        file_suffix = parameter_file_suffix(group);
        file_stem = ['number_parameter_sensitivity_fdr_far_', file_suffix];
        % Finish laying out tick labels and both yyaxis labels before export.
        figure(fig);
        drawnow;
        savefig(fig, fullfile(output_dir, [file_stem, '.fig']));
        exportgraphics(fig, fullfile(output_dir, [file_stem, '.png']), ...
            'Resolution', 600, 'BackgroundColor', 'white');
    end
end

function result = read_utf8_json(json_path)
% READ_UTF8_JSON 读取UTF-8 JSON。
    file_id = fopen(json_path, 'r', 'n', 'UTF-8');
    if file_id == -1
        error('plot_number_parameter_sensitivity_from_json:OpenFailed', ...
            '无法打开JSON：%s', json_path);
    end
    cleaner = onCleanup(@() fclose(file_id)); %#ok<NASGU>
    json_text = fread(file_id, Inf, '*char')';
    result = jsondecode(json_text);
end

function points = valid_points(points)
% VALID_POINTS 移除尚未完成的JSON检查点占位记录。
    keep = false(numel(points), 1);
    for index = 1:numel(points)
        keep(index) = isfield(points(index), 'summary') && ...
            ~isempty(points(index).summary) && ...
            isfield(points(index).summary, 'historical_fdr_mean_pct');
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

function [lower_error, upper_error] = bounded_errors(mean_values, ...
    std_values, lower_bound, upper_bound)
% BOUNDED_ERRORS 将显示误差棒裁剪到指标的物理取值范围。
    lower_error = min(std_values, max(mean_values - lower_bound, 0));
    upper_error = min(std_values, max(upper_bound - mean_values, 0));
end

function add_default_line(ax, default_value)
% ADD_DEFAULT_LINE 标出论文默认参数。
    xline(ax, default_value, 'k--', 'LineWidth', 1.2, ...
        'HandleVisibility', 'off');
end

function format_parameter_axes(ax, group, x)
% FORMAT_PARAMETER_AXES 统一敏感性子图格式。
    grid(ax, 'on');
    box(ax, 'on');
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 16, ...
        'TickLabelInterpreter', 'tex');
    if strcmp(group.x_scale, 'log')
        set(ax, 'XScale', 'log');
    end
    xticks(ax, x);

    % Explicit labels avoid missing characters in high-resolution PNGs.
    % Keep powers-of-ten notation when the parameter uses a log scale.
    if strcmp(group.x_scale, 'log')
        exponents = log10(x);
        if all(abs(exponents - round(exponents)) < 1e-10)
            tick_labels = arrayfun(@(value) sprintf('10^{%d}', ...
                round(value)), exponents, 'UniformOutput', false);
        else
            tick_labels = arrayfun(@(value) sprintf('%g', value), ...
                x, 'UniformOutput', false);
        end
    else
        tick_labels = arrayfun(@(value) sprintf('%g', value), ...
            x, 'UniformOutput', false);
    end
    xticklabels(ax, tick_labels);
    add_x_axis_padding(ax, group, x);
    % xlabel(ax, parameter_axis_label(group), 'Interpreter', 'tex');
end

function add_x_axis_padding(ax, group, x)
% ADD_X_AXIS_PADDING Keep endpoint ticks clear of the two y axes.
    if numel(unique(x)) < 2
        return;
    end

    if strcmp(group.x_scale, 'log')
        log_limits = [min(log10(x)), max(log10(x))];
        padding = 0.05 * diff(log_limits);
        xlim(ax, 10 .^ [log_limits(1) - padding, ...
            log_limits(2) + padding]);
    else
        data_limits = [min(x), max(x)];
        padding = 0.05 * diff(data_limits);
        xlim(ax, [data_limits(1) - padding, data_limits(2) + padding]);
    end
end

function position_y_axis_labels(fdr_label, far_label)
% POSITION_Y_AXIS_LABELS Fix yyaxis label locations for raster export.
    set(fdr_label, 'Units', 'normalized', ...
        'Position', [-0.12, 0.5, 0], ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'middle');
    set(far_label, 'Units', 'normalized', ...
        'Position', [1.12, 0.5, 0], ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'middle');
end

function add_y_axis_headroom(ax)
% ADD_Y_AXIS_HEADROOM Prevent markers and error-bar caps touching the top.
    yyaxis(ax, 'left');
    add_current_axis_headroom(ax);
    yyaxis(ax, 'right');
    add_current_axis_headroom(ax);
end

function add_current_axis_headroom(ax)
% ADD_CURRENT_AXIS_HEADROOM Add a small display-only margin above the data.
    limits = ylim(ax);
    span = max(diff(limits), eps);
    upper_limit = limits(2) + max(0.05 * span, 0.05);
    ylim(ax, [limits(1), upper_limit]);
end

function label = parameter_axis_label(group)
% PARAMETER_AXIS_LABEL 返回TeX横轴标签。
    switch group.parameter_name
        case 'lambda'
            label = '\lambda';
        case 'dictionary_size'
            label = 'Dictionary Size K';
        case 'sparsity'
            label = 'Sparsity s';
        case 'aar_threshold'
            label = 'AAR Threshold \rho';
        case 'psp_threshold'
            label = 'PSP Threshold \eta';
        otherwise
            label = group.display_name;
    end
end

function text_value = parameter_title(group)
% PARAMETER_TITLE 返回单图参数标题。
    switch group.parameter_name
        case 'lambda'
            text_value = 'Regularization \lambda';
        case 'dictionary_size'
            text_value = 'Dictionary Size K';
        case 'sparsity'
            text_value = 'Sparsity s';
        case 'aar_threshold'
            text_value = 'AAR Threshold \rho';
        case 'psp_threshold'
            text_value = 'PSP Threshold \eta';
        otherwise
            text_value = group.display_name;
    end
end

function suffix = parameter_file_suffix(group)
% PARAMETER_FILE_SUFFIX 返回易读的输出文件参数后缀。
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
            suffix = group.parameter_name;
    end
end
