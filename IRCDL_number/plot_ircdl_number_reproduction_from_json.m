function plot_ircdl_number_reproduction_from_json()
% PLOT_IRCDL_NUMBER_REPRODUCTION_FROM_JSON 绘制IRCDL复现结果。
%
% 当前脚本用途：
%   只读取可直接修改的JSON结果，生成论文数值实验对应的最终nRE监测
%   图、正常样本工况识别图，以及平均准确率/遗忘率总体变化图。
%
% 输入：
%   ./results/ircdl_number_reproduction_results.json
%
% 输出目录：
%   ./results/
%
% 输出文件：
%   ircdl_number_monitoring.fig/.png；
%   ircdl_number_mode_identification.fig/.png；
%   ircdl_number_continual_metrics.fig/.png。
%   PNG均以600 dpi导出，FIG保持可编辑并在交互运行时显示。

    this_dir = fileparts(mfilename('fullpath'));
    result_dir = fullfile(this_dir, 'results');
    json_path = fullfile(result_dir, ...
        'ircdl_number_reproduction_results.json');
    if ~isfile(json_path)
        error('plot_ircdl_number_reproduction_from_json:MissingJson', ...
            '未找到输入JSON：%s', json_path);
    end
    result = jsondecode(fileread(json_path));
    trace = result.first_repeat_plot_trace;

    create_monitoring_figure(result_dir, trace);
    create_mode_identification_figure(result_dir, trace);
    create_continual_metrics_figure(result_dir, result);
    fprintf('IRCDL数值复现图已保存到：%s\n', result_dir);
end

function create_monitoring_figure(result_dir, trace)
    nre = max(double(trace.monitoring_nRE(:)), 1e-7);
    is_fault = logical(trace.monitoring_is_fault(:));
    sample_index = (1:numel(nre))';
    figure_handle = figure('Name', 'IRCDL Numerical Monitoring', ...
        'Color', 'w', 'Visible', 'on', 'Position', [80, 80, 1120, 440]);
    axes_handle = axes(figure_handle, 'Position', [0.09, 0.15, 0.88, 0.79]);
    hold(axes_handle, 'on');
    semilogy(axes_handle, sample_index(~is_fault), nre(~is_fault), '.', ...
        'Color', [0.20, 0.45, 0.75], 'MarkerSize', 5, ...
        'DisplayName', 'Normal samples');
    semilogy(axes_handle, sample_index(is_fault), nre(is_fault), '.', ...
        'Color', [0.25, 0.65, 0.35], 'MarkerSize', 5, ...
        'DisplayName', 'Faulty samples');
    yline(axes_handle, 1, '-', 'Color', [0.90, 0.15, 0.15], ...
        'LineWidth', 1.5, 'DisplayName', 'Control limit');
    for boundary = 1000.5:1000:3000.5
        xline(axes_handle, boundary, ':', 'Color', [0.55, 0.55, 0.55], ...
            'HandleVisibility', 'off');
    end
    text(axes_handle, [500, 1500, 2500, 3500], ...
        repmat(max(nre) * 0.55, 1, 4), {'M1', 'M2', 'M3', 'M4'}, ...
        'HorizontalAlignment', 'center', 'FontName', 'Times New Roman', ...
        'FontSize', 11);
    xlabel(axes_handle, 'Sample Number');
    ylabel(axes_handle, 'Normalized Reconstruction Error (nRE)');
    title(axes_handle, 'IRCDL Final Monitoring Results');
    set_common_axes_style(axes_handle);
    xlim(axes_handle, [1, numel(nre)]);
    legend(axes_handle, 'Location', 'northoutside', ...
        'Orientation', 'horizontal', 'Box', 'off');
    drawnow;
    save_figure_pair(figure_handle, result_dir, 'ircdl_number_monitoring');
end

function create_mode_identification_figure(result_dir, trace)
    selected = double(trace.normal_selected_mode(:));
    truth = double(trace.normal_true_mode(:));
    sample_index = (1:numel(selected))';
    figure_handle = figure('Name', 'IRCDL Mode Identification', ...
        'Color', 'w', 'Visible', 'on', 'Position', [100, 100, 1000, 390]);
    axes_handle = axes(figure_handle, 'Position', [0.09, 0.16, 0.88, 0.76]);
    hold(axes_handle, 'on');
    stairs(axes_handle, sample_index, truth, '-', ...
        'Color', [0.20, 0.20, 0.20], 'LineWidth', 2.1, ...
        'DisplayName', 'True mode');
    plot(axes_handle, sample_index, selected, '.', ...
        'Color', [0.90, 0.28, 0.20], 'MarkerSize', 4, ...
        'DisplayName', 'Identified mode');
    xlabel(axes_handle, 'Normal Sample Number');
    ylabel(axes_handle, 'Mode Label');
    title(axes_handle, 'IRCDL Mode Identification of Normal Test Data');
    yticks(axes_handle, 1:4);
    ylim(axes_handle, [0.75, 4.25]);
    xlim(axes_handle, [1, numel(selected)]);
    set_common_axes_style(axes_handle);
    legend(axes_handle, 'Location', 'northwest', 'Box', 'off');
    drawnow;
    save_figure_pair(figure_handle, result_dir, ...
        'ircdl_number_mode_identification');
end

function create_continual_metrics_figure(result_dir, result)
    stages = 1:double(result.n_modes);
    accuracy_mean = double(result.average_accuracy_all_modes_mean_pct(:))';
    accuracy_std = double(result.average_accuracy_all_modes_std_pct(:))';
    forgetting_mean = double(result.forgetting_rate_mean_pct(:))';
    forgetting_std = double(result.forgetting_rate_std_pct(:))';
    reference_accuracy = ...
        double(result.paper_reference.average_accuracy_mean_pct(:))';

    figure_handle = figure('Name', 'IRCDL Continual Metrics', ...
        'Color', 'w', 'Visible', 'on', 'Position', [120, 80, 1050, 430]);
    tiled = tiledlayout(figure_handle, 1, 2, 'TileSpacing', 'compact', ...
        'Padding', 'compact');

    accuracy_axes = nexttile(tiled, 1);
    hold(accuracy_axes, 'on');
    errorbar(accuracy_axes, stages, accuracy_mean, accuracy_std, '-o', ...
        'Color', [0.15, 0.42, 0.72], 'MarkerFaceColor', [0.15, 0.42, 0.72], ...
        'LineWidth', 1.7, 'CapSize', 7, 'DisplayName', 'Reproduction');
    plot(accuracy_axes, stages, reference_accuracy, '--s', ...
        'Color', [0.90, 0.35, 0.12], 'MarkerFaceColor', 'w', ...
        'LineWidth', 1.5, 'DisplayName', 'Paper Table II');
    xlabel(accuracy_axes, 'Training Phase');
    ylabel(accuracy_axes, 'Average Monitoring Accuracy (%)');
    title(accuracy_axes, '(a) Average Monitoring Accuracy');
    xlim(accuracy_axes, [0.8, 4.2]);
    xticks(accuracy_axes, stages);
    ylim(accuracy_axes, [55, 102]);
    set_common_axes_style(accuracy_axes);
    legend(accuracy_axes, 'Location', 'northwest', 'Box', 'off');

    forgetting_axes = nexttile(tiled, 2);
    valid_stages = 2:double(result.n_modes);
    errorbar(forgetting_axes, valid_stages, ...
        forgetting_mean(valid_stages), forgetting_std(valid_stages), '-o', ...
        'Color', [0.18, 0.58, 0.32], ...
        'MarkerFaceColor', [0.18, 0.58, 0.32], ...
        'LineWidth', 1.7, 'CapSize', 7);
    xlabel(forgetting_axes, 'Training Phase');
    ylabel(forgetting_axes, 'Average Forgetting Rate (%)');
    title(forgetting_axes, '(b) Average Forgetting Rate');
    xlim(forgetting_axes, [1.8, 4.2]);
    xticks(forgetting_axes, valid_stages);
    maximum_forgetting = max(forgetting_mean(valid_stages) + ...
        forgetting_std(valid_stages), [], 'omitnan');
    ylim(forgetting_axes, [0, max(0.5, 1.25 * maximum_forgetting)]);
    set_common_axes_style(forgetting_axes);

    drawnow;
    save_figure_pair(figure_handle, result_dir, ...
        'ircdl_number_continual_metrics');
end

function set_common_axes_style(axes_handle)
    grid(axes_handle, 'on');
    box(axes_handle, 'on');
    set(axes_handle, 'FontName', 'Times New Roman', 'FontSize', 11, ...
        'LineWidth', 1, 'GridAlpha', 0.16, 'MinorGridAlpha', 0.10);
end

function save_figure_pair(figure_handle, result_dir, base_name)
    savefig(figure_handle, fullfile(result_dir, [base_name, '.fig']));
    exportgraphics(figure_handle, ...
        fullfile(result_dir, [base_name, '.png']), 'Resolution', 600);
end
