function options = ircdl_default_options(user_options)
% IRCDL_DEFAULT_OPTIONS IRCDL公式级复现的默认参数和参数校验。
%
% 当前文件用途：
%   集中定义IRCDL数值实验中的全部可复现参数。论文未明确
%   给出的权重交替次数、停止阈值和模式阈值放大比例在此显式记录。
%
% 输入：
%   user_options - 可选标量结构体，用同名字段覆盖默认值。
%
% 输出：
%   options - 完成合并和校验的参数结构体。

    defaults = struct();
    defaults.dictionary_size = 80;
    defaults.sparsity = 4;
    defaults.initial_rank = 3;
    defaults.incremental_rank = 1;
    defaults.initial_ksvd_iterations = 50;
    defaults.incremental_ksvd_iterations = 30;
    defaults.ksvd_restarts = 1;
    defaults.weight_max_iterations = 6;
    defaults.weight_tolerance = 1e-5;
    defaults.weight_ridge = 1e-8;
    defaults.weight_cap = 1e6;
    defaults.offline_weight_ridge = 1e-8;
    defaults.mode_threshold_scale = 1.05;
    defaults.confidence = 0.99;
    defaults.random_seed = 42;
    defaults.nonnegative_weights = false;
    defaults.verbose = true;

    if nargin < 1 || isempty(user_options)
        user_options = struct();
    end
    if ~isstruct(user_options) || ~isscalar(user_options)
        error('ircdl_default_options:InvalidOptions', ...
            'user_options必须是标量结构体。');
    end

    options = defaults;
    supplied = fieldnames(user_options);
    known = fieldnames(defaults);
    for index = 1:numel(supplied)
        name = supplied{index};
        if ~ismember(name, known)
            error('ircdl_default_options:UnknownOption', ...
                '未知IRCDL参数：%s。', name);
        end
        options.(name) = user_options.(name);
    end

    integer_fields = {'dictionary_size', 'sparsity', 'initial_rank', ...
        'incremental_rank', 'initial_ksvd_iterations', ...
        'incremental_ksvd_iterations', 'ksvd_restarts', ...
        'weight_max_iterations'};
    for index = 1:numel(integer_fields)
        name = integer_fields{index};
        value = options.(name);
        if ~isscalar(value) || ~isfinite(value) || value < 1 || ...
                value ~= fix(value)
            error('ircdl_default_options:InvalidInteger', ...
                '%s必须是正整数。', name);
        end
    end

    positive_fields = {'weight_tolerance', 'weight_ridge', ...
        'weight_cap', 'offline_weight_ridge', 'mode_threshold_scale'};
    for index = 1:numel(positive_fields)
        name = positive_fields{index};
        value = options.(name);
        if ~isscalar(value) || ~isfinite(value) || value <= 0
            error('ircdl_default_options:InvalidPositiveValue', ...
                '%s必须是有限正数。', name);
        end
    end
    if ~isscalar(options.confidence) || options.confidence <= 0 || ...
            options.confidence >= 1
        error('ircdl_default_options:InvalidConfidence', ...
            'confidence必须严格位于0和1之间。');
    end
    if ~isscalar(options.random_seed) || ~isfinite(options.random_seed) || ...
            options.random_seed < 0 || options.random_seed ~= fix(options.random_seed)
        error('ircdl_default_options:InvalidSeed', ...
            'random_seed必须是非负整数。');
    end
    if ~(islogical(options.verbose) && isscalar(options.verbose))
        error('ircdl_default_options:InvalidVerbose', ...
            'verbose必须是逻辑标量。');
    end
    if ~(islogical(options.nonnegative_weights) && ...
            isscalar(options.nonnegative_weights))
        error('ircdl_default_options:InvalidNonnegativeWeights', ...
            'nonnegative_weights必须是逻辑标量。');
    end
end
