function [stage_models, training_details] = ...
    ircdl_fit_sequence(training_modes, user_options)
% IRCDL_FIT_SEQUENCE 按工况顺序训练IRCDL阶段模型。
%
% 当前文件用途：
%   复现论文算法1和算法2。第1工况先训练完整字典并提取初始低秩
%   因子；每个后续工况只追加由当前独立字典主导奇异分量得到的增量
%   低秩因子，历史U、V保持冻结。随后使用论文自适应权重选择器计算
%   当前工况训练残差和99%分量控制限，并将旧控制限原样保留。
%
% 输入：
%   training_modes - 工况元胞数组，每项为“变量数 x 样本数”；
%   user_options   - 可选IRCDL参数覆盖结构体。
%
% 输出：
%   stage_models    - 每个学习阶段可独立执行在线监测的模型；
%   training_details- 独立字典、低秩因子和训练残差等复现信息。

    if nargin < 2
        user_options = struct();
    end
    options = ircdl_default_options(user_options);
    validate_training_modes(training_modes, options);
    rng(options.random_seed, 'twister');

    n_modes = numel(training_modes);
    n_features = size(training_modes{1}, 1);
    stage_models = cell(n_modes, 1);
    independent_dictionaries = cell(n_modes, 1);
    component_models = cell(n_modes, 1);
    component_limits = nan(1, n_modes);
    limit_details = cell(n_modes, 1);
    training_residuals = cell(n_modes, 1);
    incremental_U = cell(n_modes, 1);
    incremental_V = cell(n_modes, 1);
    incremental_weights = cell(n_modes, 1);
    historical_fit_weights = cell(n_modes, 1);
    restart_control_limits = cell(n_modes, 1);
    selected_restarts = zeros(1, n_modes);

    global_U = [];
    global_V = [];

    for mode = 1:n_modes
        mode_timer = tic;
        samples = training_modes{mode};
        if mode == 1
            n_iterations = options.initial_ksvd_iterations;
            retained_rank = options.initial_rank;
        else
            n_iterations = options.incremental_ksvd_iterations;
            retained_rank = options.incremental_rank;
        end

        best_score = inf;
        best_candidate = struct();
        current_restart_limits = nan(1, options.ksvd_restarts);
        for restart = 1:options.ksvd_restarts
            initial_dictionary = randn( ...
                n_features, options.dictionary_size);
            initial_dictionary = initial_dictionary ./ ...
                max(vecnorm(initial_dictionary), 1e-12);
            [candidate_dictionary, ~] = ircdl_ksvd(samples, ...
                initial_dictionary, options.sparsity, n_iterations);
            [left_vectors, singular_values, right_vectors] = ...
                svd(candidate_dictionary, 'econ');
            candidate_rank = min([retained_rank, size(left_vectors, 2), ...
                size(right_vectors, 2)]);
            candidate_U = left_vectors(:, 1:candidate_rank);
            candidate_weights = diag(singular_values(1:candidate_rank, ...
                1:candidate_rank));
            candidate_V = right_vectors(:, 1:candidate_rank)';

            if mode == 1
                candidate_global_U = candidate_U;
                candidate_global_V = candidate_V;
                candidate_training_weights = candidate_weights;
                candidate_historical_weights = [];
            else
                candidate_low_rank = candidate_U * ...
                    diag(candidate_weights) * candidate_V;
                dictionary_remainder = ...
                    candidate_dictionary - candidate_low_rank;
                candidate_historical_weights = fit_diagonal_weights( ...
                    global_U, global_V, dictionary_remainder, ...
                    options.offline_weight_ridge);
                candidate_global_U = [global_U, candidate_U];
                candidate_global_V = [global_V; candidate_V];
                candidate_training_weights = [ ...
                    candidate_historical_weights; candidate_weights];
            end

            candidate_component = struct();
            candidate_component.mode = mode;
            candidate_component.U = candidate_global_U;
            candidate_component.V = candidate_global_V;
            candidate_component.initial_weights = ...
                candidate_training_weights;
            candidate_residuals = ircdl_adaptive_reconstruct( ...
                candidate_component, samples, options);
            [candidate_limit, candidate_limit_detail] = ...
                ircdl_kde_limit(candidate_residuals, options.confidence);
            current_restart_limits(restart) = candidate_limit;

            if candidate_limit < best_score
                best_score = candidate_limit;
                best_candidate.dictionary = candidate_dictionary;
                best_candidate.current_U = candidate_U;
                best_candidate.current_V = candidate_V;
                best_candidate.current_weights = candidate_weights;
                best_candidate.historical_weights = ...
                    candidate_historical_weights;
                best_candidate.global_U = candidate_global_U;
                best_candidate.global_V = candidate_global_V;
                best_candidate.training_weights = ...
                    candidate_training_weights;
                best_candidate.component = candidate_component;
                best_candidate.residuals = candidate_residuals;
                best_candidate.limit_detail = candidate_limit_detail;
                selected_restarts(mode) = restart;
            end
        end

        independent_dictionary = best_candidate.dictionary;
        current_U = best_candidate.current_U;
        current_V = best_candidate.current_V;
        current_weights = best_candidate.current_weights;
        historical_weights = best_candidate.historical_weights;
        global_U = best_candidate.global_U;
        global_V = best_candidate.global_V;
        component = best_candidate.component;
        current_residuals = best_candidate.residuals;
        component.control_limit = best_score;
        limit_details{mode} = best_candidate.limit_detail;
        independent_dictionaries{mode} = independent_dictionary;
        restart_control_limits{mode} = current_restart_limits;

        incremental_U{mode} = current_U;
        incremental_V{mode} = current_V;
        incremental_weights{mode} = current_weights;
        historical_fit_weights{mode} = historical_weights;

        training_residuals{mode} = current_residuals;
        component_models{mode} = component;
        component_limits(mode) = component.control_limit;

        stage_model = struct();
        stage_model.method = 'IRCDL formula-level reproduction';
        stage_model.n_modes = mode;
        stage_model.component_models = component_models(1:mode);
        stage_model.component_limits = component_limits(1:mode);
        stage_model.mode_identification_threshold = ...
            options.mode_threshold_scale * max(component_limits(1:mode));
        stage_model.U = global_U;
        stage_model.V = global_V;
        stage_model.options = options;
        stage_models{mode} = stage_model;

        if options.verbose
            fprintf(['IRCDL阶段M%d：累计秩=%d，重启=%d/%d，', ...
                '分量控制限=%.6g，模式阈值=%.6g，耗时=%.2fs\n'], ...
                mode, size(global_U, 2), selected_restarts(mode), ...
                options.ksvd_restarts, ...
                component.control_limit, ...
                stage_model.mode_identification_threshold, toc(mode_timer));
        end
    end

    training_details = struct();
    training_details.options = options;
    training_details.independent_dictionaries = independent_dictionaries;
    training_details.incremental_U = incremental_U;
    training_details.incremental_V = incremental_V;
    training_details.incremental_weights = incremental_weights;
    training_details.historical_fit_weights = historical_fit_weights;
    training_details.training_residuals = training_residuals;
    training_details.component_limits = component_limits;
    training_details.limit_details = limit_details;
    training_details.restart_control_limits = restart_control_limits;
    training_details.selected_restarts = selected_restarts;
end

function weights = fit_diagonal_weights(U, V, target_dictionary, ridge)
% 求解min ||target-U*diag(s)*V||_F，对应论文式(11)。
    rank_count = size(U, 2);
    basis = zeros(numel(target_dictionary), rank_count);
    for component = 1:rank_count
        basis(:, component) = reshape( ...
            U(:, component) * V(component, :), [], 1);
    end
    basis_scale = trace(basis' * basis) / max(rank_count, 1);
    if ~isfinite(basis_scale) || basis_scale <= 0
        basis_scale = 1;
    end
    weights = (basis' * basis + ridge * basis_scale * ...
        eye(rank_count)) \ (basis' * target_dictionary(:));
    weights(~isfinite(weights)) = 0;
end

function validate_training_modes(training_modes, options)
    if ~iscell(training_modes) || isempty(training_modes)
        error('ircdl_fit_sequence:InvalidTrainingModes', ...
            'training_modes必须是非空元胞数组。');
    end
    n_features = size(training_modes{1}, 1);
    for mode = 1:numel(training_modes)
        samples = training_modes{mode};
        if ~isnumeric(samples) || ~ismatrix(samples) || ...
                isempty(samples) || size(samples, 1) ~= n_features || ...
                any(~isfinite(samples), 'all')
            error('ircdl_fit_sequence:InvalidModeData', ...
                '每个工况必须是变量数一致的有限数值矩阵。');
        end
    end
    final_rank = options.initial_rank + ...
        (numel(training_modes) - 1) * options.incremental_rank;
    if final_rank > min(n_features, options.dictionary_size)
        error('ircdl_fit_sequence:RankTooLarge', ...
            ['累计秩%d超过变量维数和字典规模允许的最大秩%d，', ...
            '请减小initial_rank或incremental_rank。'], ...
            final_rank, min(n_features, options.dictionary_size));
    end
    if options.sparsity > options.dictionary_size
        error('ircdl_fit_sequence:SparsityTooLarge', ...
            '稀疏度不能大于字典规模。');
    end
end
