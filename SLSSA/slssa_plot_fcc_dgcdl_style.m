function figure_handle = slssa_plot_fcc_dgcdl_style(scores, control_limit, ...
        mode_boundaries, fault_spans, fdr, far, overall_fdr, overall_far, ...
        png_path, fig_path, figure_visible)
% SLSSA_PLOT_FCC_DGCDL_STYLE 按DgCDL催化FCC图的逻辑绘制SLSSA监测图。
%
% 当前脚本用途：
%   将三个FCC工况的SLSSA T^2统计量顺序拼接，在对数纵轴上绘制统计量、
%   KDE控制限、实际故障区间和工况边界，并在每个工况上方标注相应的
%   FDR/FAR，在标题中标注总体FDR/FAR。
%
% 输入：
%   scores          - 三个工况顺序拼接的T^2统计量；
%   control_limit   - SLSSA的KDE监测控制限；
%   mode_boundaries - 各工况在拼接序列中的结束位置；
%   fault_spans     - 各工况故障段在拼接序列中的全局起止位置；
%   fdr、far        - 三个工况各自的FDR和FAR（0--1比例）；
%   overall_fdr、overall_far - 总体FDR和FAR（0--1比例）；
%   png_path、fig_path - PNG及可编辑FIG输出路径；
%   figure_visible  - 'on'或'off'。
%
% 输出：
%   figure_handle - 生成的MATLAB图窗句柄；
%   PNG按600 dpi输出，FIG保留全部可编辑绘图对象。

    scores = double(scores(:)).';
    mode_boundaries = double(mode_boundaries(:)).';
    fault_spans = double(fault_spans);
    fdr = double(fdr(:)).';
    far = double(far(:)).';
    n_modes = numel(mode_boundaries);
    if numel(fdr) ~= n_modes || numel(far) ~= n_modes
        error('slssa_plot_fcc_dgcdl_style:MetricSizeMismatch', ...
            'FDR/FAR数量必须与工况数量一致。');
    end
    if size(fault_spans, 1) ~= n_modes || size(fault_spans, 2) ~= 2
        error('slssa_plot_fcc_dgcdl_style:FaultSpanSizeMismatch', ...
            'fault_spans必须为工况数x2矩阵。');
    end

    positive_values = [scores(isfinite(scores) & scores > 0), control_limit];
    if isempty(positive_values) || ~isfinite(control_limit) || control_limit <= 0
        error('slssa_plot_fcc_dgcdl_style:InvalidLogValues', ...
            '对数纵轴要求统计量和控制限中存在有限正数。');
    end
    lower_power = floor(log10(min(positive_values)));
    upper_power = ceil(log10(max(positive_values)));
    if upper_power <= lower_power
        upper_power = lower_power + 1;
    end
    y_limits = 10 .^ [lower_power, upper_power];

    output_directory = fileparts(png_path);
    if ~isempty(output_directory) && exist(output_directory, 'dir') ~= 7
        mkdir(output_directory);
    end

    figure_handle = figure('Visible', figure_visible, 'Color', 'w', ...
        'Name', 'SLSSA FCC Monitoring (DgCDL Style)', ...
        'Position', [316, 173, 1800, 700]);
    axes_handle = axes(figure_handle);
    hold(axes_handle, 'on');

    statistic_handle = plot(axes_handle, 1:numel(scores), scores, ...
        'LineWidth', 3, 'Color', '#390099', ...
        'DisplayName', 'Statistics');
    set(axes_handle, 'YScale', 'log');
    ylim(axes_handle, y_limits);
    limit_handle = yline(axes_handle, control_limit, '--', ...
        'LineWidth', 3, 'Color', '#FF0054', ...
        'DisplayName', 'Control Limit');

    fault_handle = gobjects(0);
    for mode_index = 1:n_modes
        first_sample = max(1, fault_spans(mode_index, 1));
        last_sample = min(numel(scores), fault_spans(mode_index, 2));
        if first_sample > last_sample
            continue;
        end
        if isempty(fault_handle)
            current_fault = patch(axes_handle, ...
                [first_sample, last_sample, last_sample, first_sample], ...
                [y_limits(1), y_limits(1), y_limits(2), y_limits(2)], ...
                [255, 84, 0] / 255, 'FaceAlpha', 0.2, ...
                'EdgeColor', 'none', 'DisplayName', 'Fault Zone');
            fault_handle = current_fault;
        else
            current_fault = patch(axes_handle, ...
                [first_sample, last_sample, last_sample, first_sample], ...
                [y_limits(1), y_limits(1), y_limits(2), y_limits(2)], ...
                [255, 84, 0] / 255, 'FaceAlpha', 0.2, ...
                'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
        if exist('uistack', 'file') == 2
            uistack(current_fault, 'bottom');
        end
    end

    boundary_handle = gobjects(0);
    for mode_index = 1:max(n_modes - 1, 0)
        if isempty(boundary_handle)
            current_boundary = xline(axes_handle, ...
                mode_boundaries(mode_index), '--', 'LineWidth', 5, ...
                'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
            boundary_handle = current_boundary;
        else
            xline(axes_handle, mode_boundaries(mode_index), '--', ...
                'LineWidth', 5, 'Color', '#FFBD00', ...
                'HandleVisibility', 'off');
        end
    end

    xlim(axes_handle, [1, numel(scores)]);
    if numel(scores) >= 500
        xticks(axes_handle, 500:500:numel(scores));
    end
    xlabel(axes_handle, 'Samples');
    ylabel(axes_handle, 'T^2', 'Interpreter', 'tex');
    grid(axes_handle, 'off');
    box(axes_handle, 'on');
    set(axes_handle, 'FontSize', 28, 'FontName', 'Times New Roman', ...
        'FontWeight', 'bold', 'LineWidth', 1);

    text_height = 0.98 * y_limits(2);
    for mode_index = 1:n_modes
        if mode_index == 1
            segment_start = 1;
        else
            segment_start = mode_boundaries(mode_index - 1) + 1;
        end
        segment_end = mode_boundaries(mode_index);
        label = sprintf('FDR=%.2f%% , FAR=%.2f%%', ...
            100 * fdr(mode_index), 100 * far(mode_index));
        text(axes_handle, (segment_start + segment_end) / 2, ...
            text_height, label, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'top', 'FontName', 'Times New Roman', ...
            'FontSize', 28, 'Color', [0.2, 0.2, 0.2], ...
            'Interpreter', 'none', 'FontWeight', 'bold');
    end

    title(axes_handle, sprintf('FDR=%.2f%%, FAR=%.2f%%', ...
        100 * overall_fdr, 100 * overall_far), ...
        'Interpreter', 'none', 'FontName', 'Times New Roman', ...
        'FontSize', 28, 'FontWeight', 'bold');

    legend_handles = [statistic_handle, limit_handle];
    if ~isempty(fault_handle)
        legend_handles(end + 1) = fault_handle;
    end
    if ~isempty(boundary_handle)
        legend_handles(end + 1) = boundary_handle;
    end
    legend_handle = legend(axes_handle, legend_handles, ...
        'FontName', 'Times New Roman', 'FontSize', 20, ...
        'FontWeight', 'bold', 'Box', 'on');
    legend_handle.Units = 'normalized';
    legend_handle.Position = [0.1388888904, 0.5876507973, ...
        0.1316666636, 0.1849999947];

    hold(axes_handle, 'off');
    drawnow;
    savefig(figure_handle, fig_path);
    exportgraphics(figure_handle, png_path, 'Resolution', 600, ...
        'BackgroundColor', 'white');
    if strcmpi(figure_visible, 'off')
        close(figure_handle);
    else
        figure(figure_handle);
    end
end
