function plot_ircdl_dgcdl_number_from_json()
% PLOT_IRCDL_DGCDL_NUMBER_FROM_JSON 绘制IRCDL五工况监测图。
%
% 当前脚本用途：
%   只读取IRCDL数值结果JSON，按DgCDL_number/results/
%   dgcdl_number_monitoring.fig的样式绘制5000个样本的监测曲线。
%
% 输入：
%   ./results/ircdl_number_monitoring_results.json
%
% 输出目录与文件名：
%   ./results/ircdl_number_monitoring.fig
%   ./results/ircdl_number_monitoring.png（600 dpi）

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    json_path = fullfile(output_dir, ...
        'ircdl_number_monitoring_results.json');
    if ~isfile(json_path)
        error('plot_ircdl_dgcdl_number_from_json:MissingJson', ...
            '未找到绘图输入JSON：%s', json_path);
    end
    result = jsondecode(fileread(json_path));
    statistics = double(result.statistics_nRE(:))';
    labels = double(result.labels(:))';
    mode_boundaries = double(result.mode_boundaries(:))';
    control_limit = double(result.control_limit);

    figure_handle = figure('Name', 'IRCDL Number Monitoring', ...
        'Color', 'w', 'Visible', 'on', ...
        'Position', [100, 100, 1600, 600]);
    axes_handle = axes(figure_handle);
    samples = 1:numel(statistics);
    statistics_line = plot(axes_handle, samples, statistics, ...
        'LineWidth', 1.5, 'Color', '#390099', ...
        'DisplayName', 'Statistics');
    hold(axes_handle, 'on');
    control_line = yline(axes_handle, control_limit, '--', ...
        'LineWidth', 2, 'Color', '#FF0054', ...
        'DisplayName', 'Control Limit');
    y_limits = ylim(axes_handle);

    boundary_line = gobjects(0);
    for mode = 1:numel(mode_boundaries)-1
        boundary_line = xline(axes_handle, mode_boundaries(mode), '--', ...
            'LineWidth', 1.5, 'Color', '#FFBD00', ...
            'DisplayName', 'Mode Boundary');
    end

    fault_patch = gobjects(0);
    for mode = 1:numel(mode_boundaries)
        if mode == 1
            mode_start = 1;
        else
            mode_start = mode_boundaries(mode - 1) + 1;
        end
        mode_end = mode_boundaries(mode);
        first_fault = find(labels(mode_start:mode_end) == 1, 1, 'first');
        if ~isempty(first_fault)
            fault_start = mode_start + first_fault - 1;
            fault_patch = patch(axes_handle, ...
                [fault_start, mode_end, mode_end, fault_start], ...
                [y_limits(1), y_limits(1), y_limits(2), y_limits(2)], ...
                [255, 84, 0] / 255, 'FaceAlpha', 0.15, ...
                'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
        end
    end

    xlabel(axes_handle, 'Samples');
    ylabel(axes_handle, 'nRE');
    title(axes_handle, sprintf('IRCDL: FDR=%.2f%%, FAR=%.2f%%', ...
        result.FDR_pct, result.FAR_pct), ...
        'FontSize', 18, 'FontName', 'Times New Roman', ...
        'FontWeight', 'bold');
    grid(axes_handle, 'off');
    xlim(axes_handle, [1, numel(statistics)]);
    set(axes_handle, 'FontName', 'Times New Roman', 'FontSize', 14, ...
        'LineWidth', 1);

    legend_items = [statistics_line, control_line];
    if ~isempty(fault_patch)
        legend_items = [legend_items, fault_patch];
    end
    if ~isempty(boundary_line)
        legend_items = [legend_items, boundary_line];
    end
    legend(axes_handle, legend_items, 'Location', 'northeast');

    drawnow;
    savefig(figure_handle, fullfile(output_dir, ...
        'ircdl_number_monitoring.fig'));
    exportgraphics(figure_handle, fullfile(output_dir, ...
        'ircdl_number_monitoring.png'), 'Resolution', 600);
    fprintf('IRCDL监测图已保存到：%s\n', output_dir);
end
