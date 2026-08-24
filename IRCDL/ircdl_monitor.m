function monitoring = ircdl_monitor(stage_model, samples)
% IRCDL_MONITOR 执行自适应权重、模式识别和nRE故障监测。
%
% 对每个已学习模式的前缀低秩模型计算重构误差，选择第一个满足
% R_i<=Th的模式；若没有模式满足阈值，则选择原始重构误差最小者。
% 最终使用论文式(25)的nRE=R_i/Rtr_i，nRE>1判为故障。

    n_modes = stage_model.n_modes;
    n_samples = size(samples, 2);
    residual_matrix = nan(n_modes, n_samples);
    for mode = 1:n_modes
        residual_matrix(mode, :) = ircdl_adaptive_reconstruct( ...
            stage_model.component_models{mode}, samples, ...
            stage_model.options);
    end

    selected_mode = zeros(1, n_samples);
    selected_residual = zeros(1, n_samples);
    normalized_error = zeros(1, n_samples);
    for sample = 1:n_samples
        first_match = find(residual_matrix(:, sample) <= ...
            stage_model.mode_identification_threshold, 1, 'first');
        if isempty(first_match)
            [~, first_match] = min(residual_matrix(:, sample));
        end
        selected_mode(sample) = first_match;
        selected_residual(sample) = residual_matrix(first_match, sample);
        normalized_error(sample) = selected_residual(sample) / ...
            max(stage_model.component_limits(first_match), eps);
    end

    monitoring.residual_matrix = residual_matrix;
    monitoring.selected_mode = selected_mode;
    monitoring.selected_residual = selected_residual;
    monitoring.normalized_error = normalized_error;
    monitoring.alarm = normalized_error > 1;
end
