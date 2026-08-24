function smoke_test_ircdl()
% SMOKE_TEST_IRCDL 使用小型合成数据检查IRCDL核心实现。
%
% 当前脚本用途：
%   以3个小型工况验证低秩累计尺寸、分量控制限、模式识别、nRE和
%   故障报警输出均为有限值。该脚本不生成文件，也不替代正式实验。
%
% 输入：无。
% 输出：通过时在命令窗口打印IRCDL_SMOKE_TEST_PASSED。

    rng(7, 'twister');
    n_features = 8;
    n_samples = 80;
    training_modes = cell(3, 1);
    for mode = 1:3
        latent = randn(3, n_samples);
        mixing = randn(n_features, 3) + 0.15 * mode;
        training_modes{mode} = mixing * latent + ...
            0.03 * randn(n_features, n_samples);
        training_modes{mode} = normalize_rows(training_modes{mode});
    end

    options = struct('dictionary_size', 8, 'sparsity', 2, ...
        'initial_rank', 2, 'incremental_rank', 1, ...
        'initial_ksvd_iterations', 2, ...
        'incremental_ksvd_iterations', 2, ...
        'weight_max_iterations', 3, 'random_seed', 7, ...
        'verbose', false);
    [models, details] = ircdl_fit_sequence(training_modes, options);
    assert(numel(models) == 3 && size(models{3}.U, 2) == 4, ...
        'IRCDL累计低秩尺寸错误。');
    assert(all(isfinite(details.component_limits)) && ...
        all(details.component_limits > 0), 'IRCDL控制限无效。');

    monitoring = ircdl_monitor(models{3}, training_modes{2}(:, 1:20));
    assert(numel(monitoring.normalized_error) == 20, ...
        'IRCDL监测样本数错误。');
    assert(all(isfinite(monitoring.normalized_error)) && ...
        all(monitoring.selected_mode >= 1 & monitoring.selected_mode <= 3), ...
        'IRCDL监测输出无效。');
    disp('IRCDL_SMOKE_TEST_PASSED');
end

function standardized = normalize_rows(samples)
    mu = mean(samples, 2);
    sigma = std(samples, 0, 2);
    sigma(sigma < 1e-8) = 1;
    standardized = (samples - mu) ./ sigma;
end
