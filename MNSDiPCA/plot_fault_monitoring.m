function fig = plot_fault_monitoring(fault_id, seg_info, Results, Stats, opts)
%PLOT_FAULT_MONITORING Plot monitoring statistics for one fault sequence.
%
%   fig = plot_fault_monitoring(fault_id, seg_info, Results, Stats, opts)
%
%   Results: struct from Online_Monitoring with fields T_phi, T_c
%   seg_info: from build_fault_test_sequence (mode and segment boundaries)

    if nargin < 5
        opts = struct();
    end

    T_phi = Results.T_phi(:);
    T_c   = Results.T_c(:);
    N = numel(T_phi);
    t = (1:N).';

    mode_ids = unique(seg_info.mode_id(:).');
    mode_spans = zeros(numel(mode_ids), 2);
    for i = 1:numel(mode_ids)
        idx = find(seg_info.mode_id == mode_ids(i));
        mode_spans(i, 1) = min(seg_info.start_idx(idx));
        mode_spans(i, 2) = max(seg_info.end_idx(idx));
    end

    fault_idx = find(seg_info.is_fault);
    fault_spans = [seg_info.start_idx(fault_idx), seg_info.end_idx(fault_idx)];

    boundary_x = [];
    if size(mode_spans, 1) > 1
        boundary_x = mode_spans(1:end-1, 2);
    end

    style.line_color = '#390099';
    style.cl_color = '#FF0054';
    style.fault_color = [255 84 0] / 255;
    style.boundary_color = '#FFBD00';
    style.text_color = [0.2 0.2 0.2];

    fig = figure('Name', sprintf('Fault %02d monitoring', fault_id), ...
                 'Position', [0 100 1800 800]);

    % --- Dynamic index ---
    ax1 = subplot(2,1,1);
    plot_axis(ax1, t, T_phi, Stats.Thresh_T_phi, 'T^2_{\phi}', ...
        mode_spans, fault_spans, boundary_x, ...
        get_opt_row(opts, 'fdr_phi', numel(mode_ids)), ...
        get_opt_row(opts, 'far_phi', numel(mode_ids)), ...
        true, style);

    % --- Static index ---
    ax2 = subplot(2,1,2);
    plot_axis(ax2, t, T_c, Stats.Thresh_T_c, 'T_c', ...
        mode_spans, fault_spans, boundary_x, ...
        get_opt_row(opts, 'fdr_c', numel(mode_ids)), ...
        get_opt_row(opts, 'far_c', numel(mode_ids)), ...
        false, style);
end

function vals = get_opt_row(opts, field_name, n_modes)
    vals = nan(1, n_modes);
    if isfield(opts, field_name)
        v = opts.(field_name);
        if ~isempty(v)
            v = v(:).';
            n = min(n_modes, numel(v));
            vals(1, 1:n) = v(1:n);
        end
    end
end

function plot_axis(ax, x, y, cl, y_label, mode_spans, fault_spans, ...
    boundary_x, fdr_vals, far_vals, show_legend, style)

    axes(ax);
    p1 = plot(x, y, 'LineWidth', 3, 'Color', style.line_color, ...
        'DisplayName', 'Statistic'); hold on;
    p2 = yline(cl, '--', 'LineWidth', 3, 'Color', style.cl_color, ...
        'DisplayName', 'Control Limit');

    ylims = ylim;

    p3 = [];
    for k = 1:size(fault_spans, 1)
        fs = fault_spans(k, 1);
        fe = fault_spans(k, 2);
        h = patch([fs fe fe fs], [ylims(1) ylims(1) ylims(2) ylims(2)], ...
            style.fault_color, 'FaceAlpha', 0.2, 'EdgeColor', 'none', ...
            'DisplayName', 'Fault Zone');
        if isempty(p3)
            p3 = h;
        end
    end

    p4 = [];
    for k = 1:numel(boundary_x)
        h = xline(boundary_x(k), 'k--', 'LineWidth', 5, ...
            'Color', style.boundary_color, 'DisplayName', 'Mode Boundary');
        if isempty(p4)
            p4 = h;
        end
    end

    if ~isempty(mode_spans)
        y_text = ylims(2) - 0.02 * (ylims(2) - ylims(1));
        for k = 1:size(mode_spans, 1)
            seg_start = mode_spans(k, 1);
            seg_end = mode_spans(k, 2);
            fdr = fdr_vals(k);
            far = far_vals(k);
            if ~(isnan(fdr) && isnan(far))
                fdr_txt = num_or_dash(fdr);
                far_txt = num_or_dash(far);
                label = sprintf('FDR=%s%% , FAR=%s%%', fdr_txt, far_txt);
                x_pos = (seg_start + seg_end) / 2;
                text(x_pos, y_text, label, ...
                    'HorizontalAlignment', 'center', ...
                    'VerticalAlignment', 'top', ...
                    'FontSize', 16, ...
                    'Color', style.text_color, ...
                    'Interpreter', 'none', ...
                    'FontWeight', 'bold');
            end
        end
    end

    xlabel('Samples');
    ylabel(y_label);
    grid off;

    if show_legend
        legend_handles = [p1 p2];
        if ~isempty(p3)
            legend_handles(end+1) = p3;
        end
        if ~isempty(p4)
            legend_handles(end+1) = p4;
        end
        legend(legend_handles, 'Location', 'northeast');
    end
end

function s = num_or_dash(v)
    if isnan(v)
        s = '--';
    else
        s = sprintf('%.2f', v * 100);
    end
end
