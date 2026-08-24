function figure_handle = aenpsk_plot_fcc_dgcdl_style(statistics, ...
        mode_boundaries, fault_spans, fdr, far, overall_fdr, overall_far, ...
        png_path, fig_path, figure_visible)
% AENPSK_PLOT_FCC_DGCDL_STYLE 绘制与SLSSA FCC一致风格的AE-NPSK图。
%
% 当前脚本用途：
%   绘制AE-NPSK归一化组合统计量J，并显示控制限J=1、三个实际故障区间、
%   两条工况边界、各工况FDR/FAR及总体FDR/FAR。图形布局、颜色、字体和
%   对数纵轴逻辑与SLSSA/results/FCC/slssa_fcc_t2图保持一致。
%
% 输入：
%   statistics      - 三工况顺序拼接的组合统计量J；
%   mode_boundaries - 各工况结束位置；
%   fault_spans     - 故障区间的全局起止位置；
%   fdr、far及overall_fdr、overall_far - 0--1比例监测指标；
%   png_path、fig_path - 输出路径；
%   figure_visible  - 'on'或'off'。
%
% 输出：
%   figure_handle - 图窗句柄；PNG按600 dpi输出，FIG可直接编辑。

    statistics = double(statistics(:)).';
    mode_boundaries = double(mode_boundaries(:)).';
    fault_spans = double(fault_spans);
    fdr = double(fdr(:)).';
    far = double(far(:)).';
    n_modes = numel(mode_boundaries);
    if numel(fdr) ~= n_modes || numel(far) ~= n_modes
        error('aenpsk_plot_fcc_dgcdl_style:MetricSizeMismatch', ...
            'FDR/FAR数量必须与工况数量一致。');
    end

    positive_values = [statistics(isfinite(statistics) & statistics > 0), 1];
    if isempty(positive_values)
        error('aenpsk_plot_fcc_dgcdl_style:InvalidStatistics', ...
            '对数纵轴要求统计量中存在有限正数。');
    end
    lower_power = floor(log10(min(positive_values)));
    % FCC故障样本可能使RBF特征下溢，进而令H及J接近浮点上限。
    % 这里只稳健限制画面显示范围，不裁剪原始YData，也不改变J>1报警。
    robust_upper = 10 * quantile(positive_values, 0.90);
    upper_power = ceil(log10(max(robust_upper, 1)));
    if upper_power <= lower_power
        upper_power = lower_power + 1;
    end
    y_limits = 10 .^ [lower_power, upper_power];

    output_directory = fileparts(png_path);
    if ~isempty(output_directory) && exist(output_directory, 'dir') ~= 7
        mkdir(output_directory);
    end
    figure_handle = figure('Visible', figure_visible, 'Color', 'w', ...
        'Name', 'AE-NPSK FCC Monitoring', ...
        'Position', [316, 173, 1800, 700]);
    axes_handle = axes(figure_handle);
    hold(axes_handle, 'on');

    statistic_handle = plot(axes_handle, 1:numel(statistics), statistics, ...
        'LineWidth', 3, 'Color', '#390099', ...
        'DisplayName', 'Statistics');
    set(axes_handle, 'YScale', 'log');
    ylim(axes_handle, y_limits);
    limit_handle = yline(axes_handle, 1, '--', 'LineWidth', 3, ...
        'Color', '#FF0054', 'DisplayName', 'Control Limit');

    fault_handle = gobjects(0);
    for mode_index = 1:n_modes
        first_sample = max(1, fault_spans(mode_index, 1));
        last_sample = min(numel(statistics), fault_spans(mode_index, 2));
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
            boundary_handle = xline(axes_handle, ...
                mode_boundaries(mode_index), '--', 'LineWidth', 5, ...
                'Color', '#FFBD00', 'DisplayName', 'Mode Boundary');
        else
            xline(axes_handle, mode_boundaries(mode_index), '--', ...
                'LineWidth', 5, 'Color', '#FFBD00', ...
                'HandleVisibility', 'off');
        end
    end

    xlim(axes_handle, [1, numel(statistics)]);
    if numel(statistics) >= 500
        xticks(axes_handle, 500:500:numel(statistics));
    end
    xlabel(axes_handle, 'Samples');
    ylabel(axes_handle, 'J');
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
            'FontSize', 27, 'Color', [0.2, 0.2, 0.2], ...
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
