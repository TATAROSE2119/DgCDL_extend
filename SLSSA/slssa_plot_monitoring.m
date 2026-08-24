function slssa_plot_monitoring(scores, control_limit, mode_boundaries, ...
        fault_spans, title_text, png_path, fig_path, figure_visible)
% SLSSA_PLOT_MONITORING Save a consistent T-squared monitoring curve.

    scores = scores(:).';
    x = 1:numel(scores);
    finite_values = scores(isfinite(scores));
    if isempty(finite_values)
        finite_values = 0;
    end
    y_upper = max([finite_values, control_limit, eps]);
    y_upper = 1.08 * y_upper;

    figure_handle = figure('Visible', figure_visible, ...
        'Color', 'w', 'Position', [80 100 1600 620]);
    axes_handle = axes(figure_handle);
    hold(axes_handle, 'on');

    fault_handle = gobjects(0);
    for index = 1:size(fault_spans, 1)
        first_sample = max(1, fault_spans(index, 1));
        last_sample = min(numel(scores), fault_spans(index, 2));
        if first_sample <= last_sample
            current_patch = patch(axes_handle, ...
                [first_sample last_sample last_sample first_sample], ...
                [0 0 y_upper y_upper], [255 84 0] / 255, ...
                'FaceAlpha', 0.15, 'EdgeColor', 'none', ...
                'DisplayName', 'Fault Zone');
            if isempty(fault_handle)
                fault_handle = current_patch;
            end
        end
    end

    statistic_handle = plot(axes_handle, x, scores, 'LineWidth', 1.5, ...
        'Color', [57 0 153] / 255, 'DisplayName', 'Statistics');
    limit_handle = yline(axes_handle, control_limit, '--', ...
        'LineWidth', 2, 'Color', [255 0 84] / 255, ...
        'DisplayName', 'Control Limit');

    boundary_handle = gobjects(0);
    mode_boundaries = mode_boundaries(:).';
    for index = 1:max(numel(mode_boundaries) - 1, 0)
        current_line = xline(axes_handle, mode_boundaries(index) + 0.5, '--', ...
            'LineWidth', 1.5, 'Color', [255 189 0] / 255, ...
            'DisplayName', 'Mode Boundary');
        if isempty(boundary_handle)
            boundary_handle = current_line;
        end
    end

    xlim(axes_handle, [0, max(numel(scores), 2)]);
    if numel(scores) >= 10
        xticks(axes_handle, linspace(0, numel(scores), 11));
    end
    ylim(axes_handle, [0, y_upper]);
    xlabel(axes_handle, 'Samples');
    ylabel(axes_handle, 'T^2');
    title(axes_handle, title_text, 'Interpreter', 'none', ...
        'FontName', 'Times New Roman', 'FontSize', 18, 'FontWeight', 'bold');
    set(axes_handle, 'FontSize', 10, 'FontWeight', 'normal', ...
        'LineWidth', 1, 'Box', 'on');

    legend_handles = [statistic_handle, limit_handle];
    if ~isempty(fault_handle)
        legend_handles(end + 1) = fault_handle;
    end
    if ~isempty(boundary_handle)
        legend_handles(end + 1) = boundary_handle;
    end
    legend(axes_handle, legend_handles, 'Location', 'northeast');

    output_directory = fileparts(png_path);
    if ~isempty(output_directory) && ~exist(output_directory, 'dir')
        mkdir(output_directory);
    end
    if exist('exportgraphics', 'file') == 2
        exportgraphics(figure_handle, png_path, 'Resolution', 150);
    else
        print(figure_handle, png_path, '-dpng', '-r150');
    end
    if nargin >= 7 && ~isempty(fig_path)
        savefig(figure_handle, fig_path);
    end
    drawnow;
    if strcmpi(figure_visible, 'off')
        close(figure_handle);
    else
        figure(figure_handle);
    end
end
