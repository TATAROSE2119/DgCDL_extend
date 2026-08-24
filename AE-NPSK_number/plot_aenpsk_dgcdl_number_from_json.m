function fig = plot_aenpsk_dgcdl_number_from_json()
% PLOT_AENPSK_DGCDL_NUMBER_FROM_JSON 绘制DgCDL_number同风格监测图。
%
% 输入：
%   当前文件夹/results/aenpsk_number_results.json。
%
% 输出：
%   当前文件夹/results/aenpsk_number_monitoring.fig；
%   当前文件夹/results/aenpsk_number_monitoring.png（600 dpi）。
%
% 图中统计量J=max(H/H_lim,SPE/SPE_lim)，故J>1与论文式(14)的
% “H或SPE任一超限即报警”完全等价。

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    json_path = fullfile(output_dir, 'aenpsk_number_results.json');
    result = read_json(json_path);

    statistics = double(result.statistics.normalized_combined(:)).';
    boundaries = double(result.dataset.mode_boundaries(:)).';
    fault_ranges = double(result.dataset.fault_ranges);
    fdr = result.selected_metrics.combined.FDR_pct;
    far = result.selected_metrics.combined.FAR_pct;

    fig = figure('Visible', 'on', 'Color', 'w', ...
        'Position', [100, 100, 1600, 600]);
    axes_handle = axes(fig);
    hold(axes_handle, 'on');

    finite_values = statistics(isfinite(statistics));
    if isempty(finite_values)
        error('plot_aenpsk_dgcdl_number_from_json:InvalidStatistics', ...
            'JSON中没有有限监测统计量。');
    end
    display_upper = max(2.5, quantile(finite_values, 0.995) * 1.08);
    display_upper = min(display_upper, max(finite_values) * 1.05);
    if ~isfinite(display_upper) || display_upper <= 1
        display_upper = 2.5;
    end

    fault_color = [255, 84, 0] / 255;
    p_fault_zone = gobjects(1);
    for mode = 1:size(fault_ranges, 1)
        range = fault_ranges(mode, :);
        if mode == 1
            p_fault_zone = patch(axes_handle, ...
                [range(1), range(2), range(2), range(1)], ...
                [0, 0, display_upper, display_upper], fault_color, ...
                'FaceAlpha', 0.15, 'EdgeColor', 'none', ...
                'DisplayName', 'Fault Zone');
        else
            patch(axes_handle, [range(1), range(2), range(2), range(1)], ...
                [0, 0, display_upper, display_upper], fault_color, ...
                'FaceAlpha', 0.15, 'EdgeColor', 'none', ...
                'HandleVisibility', 'off');
        end
    end

    p_statistics = plot(axes_handle, 1:numel(statistics), statistics, ...
        'LineWidth', 1.5, 'Color', '#390099', ...
        'DisplayName', 'Statistics');
    p_limit = yline(axes_handle, 1, '--', 'LineWidth', 2, ...
        'Color', '#FF0054', 'DisplayName', 'Control Limit');
    p_boundary = gobjects(1);
    for mode = 1:numel(boundaries)-1
        p_boundary = xline(axes_handle, boundaries(mode), '--', ...
            'LineWidth', 1.5, 'Color', '#FFBD00', ...
            'DisplayName', 'Mode Boundary');
    end

    hold(axes_handle, 'off');
    xlim(axes_handle, [0, numel(statistics)]);
    ylim(axes_handle, [0, display_upper]);
    xlabel(axes_handle, 'Samples', 'FontName', 'Times New Roman', ...
        'FontWeight', 'bold');
    ylabel(axes_handle, 'J', 'Interpreter', 'tex', ...
        'FontName', 'Times New Roman', 'FontWeight', 'bold');
    title(axes_handle, sprintf('FDR=%.2f%%, FAR=%.2f%%', fdr, far), ...
        'FontName', 'Times New Roman', 'FontWeight', 'bold');
    set(axes_handle, 'FontName', 'Times New Roman', 'FontSize', 24, ...
        'LineWidth', 1, 'Box', 'on','FontWeight', 'bold');
    grid(axes_handle, 'off');
    legend(axes_handle, ...
        [p_statistics, p_limit,p_fault_zone, p_boundary], ...
        'Location', 'northeast', 'FontName', 'Times New Roman', ...
        'FontWeight', 'bold', 'FontSize', 17);

    savefig(fig, fullfile(output_dir, 'aenpsk_number_monitoring.fig'));
    exportgraphics(fig, fullfile(output_dir, ...
        'aenpsk_number_monitoring.png'), 'Resolution', 600);
    figure(fig);
    drawnow;

    fprintf('AE-NPSK监测图已保存：%s\n', output_dir);
end

function value = read_json(json_path)
    if ~isfile(json_path)
        error('plot_aenpsk_dgcdl_number_from_json:MissingJSON', ...
            '找不到绘图输入JSON：%s', json_path);
    end
    file_id = fopen(json_path, 'r', 'n', 'UTF-8');
    if file_id == -1
        error('plot_aenpsk_dgcdl_number_from_json:OpenFailed', ...
            '无法打开JSON：%s', json_path);
    end
    cleaner = onCleanup(@() fclose(file_id));
    value = jsondecode(fread(file_id, Inf, '*char').');
    clear cleaner;
end
