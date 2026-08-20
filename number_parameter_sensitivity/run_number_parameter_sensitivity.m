function json_path = run_number_parameter_sensitivity(run_mode)
% RUN_NUMBER_PARAMETER_SENSITIVITY 数值仿真DgCDL参数敏感性实验。
%
% 当前脚本用途：
%   在五工况number_data上对DgCDL执行单因素参数敏感性分析，分别考察
%   正则化参数lambda、字典规模K、稀疏度s、AAR累计重要性阈值rho和
%   PSP累计能量阈值eta。每个参数点均完成五工况持续学习、阶段控制限
%   回算、历史工况回测和遗忘率计算。相同随机种子及(K,s)组合下的独立
%   K-SVD参考字典会在内存中复用，以降低重复计算量；各组中完全相同的
%   默认参数点也只计算一次，保证五条曲线上的默认点数值严格一致。
%
% 输入：
%   run_mode - 可选字符串：
%              'full'（默认），5个随机种子和完整参数范围；
%              'smoke'，仅使用默认参数和1个随机种子检查程序流程。
%
% 输入数据：
%   ../number_data/mode*_train.mat
%   ../number_data/mode*_test_normal.mat
%   ../number_data/mode*_test_fault.mat
%
% 依赖函数：
%   ../number_forgetting_evaluation/load_number_forgetting_data.m
%   ../number_forgetting_evaluation/forgetting_ksvd.m
%   ../number_forgetting_evaluation/forgetting_omp.m
%   ../number_forgetting_evaluation/evaluate_forgetting_history.m
%
% 输出目录：
%   当前文件夹/results/
%
% 主要输出：
%   number_parameter_sensitivity_results.json
%   JSON保存实验设置、每个参数点5次重复的原始指标以及均值和标准差，
%   不保存字典矩阵。绘图脚本只读取该JSON，不读取MAT或训练工作区。

    if nargin < 1 || strlength(string(run_mode)) == 0
        run_mode = 'full';
    end
    run_mode = lower(char(string(run_mode)));
    if ~ismember(run_mode, {'full', 'smoke'})
        error('run_number_parameter_sensitivity:InvalidRunMode', ...
            'run_mode必须为full或smoke。');
    end

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    forgetting_dir = fullfile(repo_root, 'number_forgetting_evaluation');
    output_dir = fullfile(this_dir, 'results');
    if ~isfolder(output_dir)
        mkdir(output_dir);
    end
    addpath(this_dir, forgetting_dir);

    default_params = struct();
    default_params.K = 16;
    default_params.sparsity = 3;
    default_params.initial_iterations = 50;
    default_params.current_iterations = 30;
    default_params.lambda = 1;
    default_params.aar_threshold = 0.90;
    default_params.psp_threshold = 0.90;
    default_params.control_limit_confidence = 0.99;

    if strcmp(run_mode, 'full')
        seed_list = 42:46;
        parameter_specs = build_parameter_specs(default_params, false);
        output_name = 'number_parameter_sensitivity_results.json';
    else
        seed_list = 42;
        parameter_specs = build_parameter_specs(default_params, true);
        output_name = 'number_parameter_sensitivity_smoke_results.json';
    end
    json_path = fullfile(output_dir, output_name);

    fprintf('\n============================================================\n');
    fprintf('五工况数值仿真：DgCDL参数敏感性实验（%s）\n', run_mode);
    fprintf('参数：lambda、K、s、AAR阈值rho、PSP阈值eta\n');
    fprintf('随机种子：%s\n', mat2str(seed_list));
    fprintf('============================================================\n');

    data = load_number_forgetting_data(data_root);
    reference_cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    point_cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    parameter_groups = initialize_parameter_groups(parameter_specs);
    total_points = sum(arrayfun(@(x) numel(x.values), parameter_specs));
    completed_points = 0;
    experiment_timer = tic;

    payload = initialize_payload(run_mode, data_root, seed_list, ...
        default_params, parameter_specs);
    payload.status = 'running';
    payload.completed_points = 0;
    payload.total_points = total_points;
    payload.parameter_groups = parameter_groups;
    write_json_file(json_path, payload);

    for group_index = 1:numel(parameter_specs)
        spec = parameter_specs(group_index);
        fprintf('\n========== 参数%s敏感性 ==========%s', ...
            spec.display_name, newline);

        for value_index = 1:numel(spec.values)
            point_timer = tic;
            parameter_value = spec.values(value_index);
            params = set_parameter_value(default_params, ...
                spec.name, parameter_value);
            fprintf('\n[%d/%d] %s = %.8g\n', completed_points + 1, ...
                total_points, spec.display_name, parameter_value);

            point_cache_key = sprintf( ...
                'K%d_s%d_lambda%.12g_rho%.12g_eta%.12g', ...
                params.K, params.sparsity, params.lambda, ...
                params.aar_threshold, params.psp_threshold);
            if isKey(point_cache, point_cache_key)
                point = point_cache(point_cache_key);
                point.parameter_value = parameter_value;
                point.reused_from_cache = true;
                point.elapsed_seconds = 0;
                parameter_groups(group_index).points(value_index) = point;
                completed_points = completed_points + 1;

                payload.parameter_groups = parameter_groups;
                payload.completed_points = completed_points;
                payload.elapsed_seconds = toc(experiment_timer);
                payload.last_completed_parameter = spec.name;
                payload.last_completed_value = parameter_value;
                write_json_file(json_path, payload);

                fprintf(['  与已完成参数点完全相同，复用实测结果；', ...
                    '未重新训练。\n']);
                continue;
            end

            dictionary_histories = cell(numel(seed_list), data.n_modes);
            for repeat = 1:numel(seed_list)
                seed = seed_list(repeat);
                cache_key = sprintf('seed%d_K%d_s%d', ...
                    seed, params.K, params.sparsity);
                if isKey(reference_cache, cache_key)
                    reference_dictionaries = reference_cache(cache_key);
                    fprintf('  重复%d/%d，种子%d：复用独立参考字典\n', ...
                        repeat, numel(seed_list), seed);
                else
                    fprintf('  重复%d/%d，种子%d：训练独立参考字典\n', ...
                        repeat, numel(seed_list), seed);
                    reference_dictionaries = train_reference_dictionaries( ...
                        data.train, params, seed);
                    reference_cache(cache_key) = reference_dictionaries;
                end

                history = train_dgcdl_from_references(data.train, ...
                    reference_dictionaries, params);
                dictionary_histories(repeat, :) = history(:)';
            end

            method_label = sprintf('DgCDL sensitivity: %s=%.8g', ...
                spec.display_name, parameter_value);
            [evaluation, ~, ~, ~] = evaluate_forgetting_history( ...
                method_label, dictionary_histories, data, ...
                params.sparsity, params.control_limit_confidence, seed_list);

            point = summarize_parameter_point(parameter_value, params, ...
                evaluation, seed_list, toc(point_timer));
            point_cache(point_cache_key) = point;
            parameter_groups(group_index).points(value_index) = point;
            completed_points = completed_points + 1;

            payload.parameter_groups = parameter_groups;
            payload.completed_points = completed_points;
            payload.elapsed_seconds = toc(experiment_timer);
            payload.last_completed_parameter = spec.name;
            payload.last_completed_value = parameter_value;
            write_json_file(json_path, payload);

            fprintf('  完成：历史准确率 %.4f%%，当前工况准确率 %.4f%%，', ...
                point.summary.historical_accuracy_mean_pct, ...
                point.summary.current_accuracy_mean_pct);
            fprintf('遗忘率 %.4f%%，历史FDR %.4f%%，历史FAR %.4f%%\n', ...
                point.summary.forgetting_rate_mean_pct, ...
                point.summary.historical_fdr_mean_pct, ...
                point.summary.historical_far_mean_pct);
        end
    end

    payload.status = 'complete';
    payload.parameter_groups = parameter_groups;
    payload.completed_points = completed_points;
    payload.elapsed_seconds = toc(experiment_timer);
    payload.finished_at = char(datetime('now', ...
        'Format', 'yyyy-MM-dd HH:mm:ss'));
    write_json_file(json_path, payload);

    fprintf('\n参数敏感性实验完成，总耗时 %.2f 分钟。\n', ...
        payload.elapsed_seconds / 60);
    fprintf('JSON结果：%s\n', json_path);
end

function specs = build_parameter_specs(default_params, smoke_test)
% BUILD_PARAMETER_SPECS 定义单因素实验范围。
    if smoke_test
        lambda_values = default_params.lambda;
        K_values = default_params.K;
        sparsity_values = default_params.sparsity;
        aar_values = default_params.aar_threshold;
        psp_values = default_params.psp_threshold;
    else
        lambda_values = [1e-2, 1e-1, 1, 10, 1e2];
        K_values = [8, 12, 16, 20, 24];
        sparsity_values = [1, 2, 3, 4, 5];
        aar_values = [0.80, 0.85, 0.90, 0.95, 0.98];
        psp_values = [0.80, 0.85, 0.90, 0.95, 0.98];
    end

    specs = repmat(struct('name', '', 'display_name', '', ...
        'values', [], 'default_value', NaN, 'x_scale', 'linear'), 5, 1);
    specs(1) = struct('name', 'lambda', 'display_name', 'lambda', ...
        'values', lambda_values, 'default_value', default_params.lambda, ...
        'x_scale', 'log');
    specs(2) = struct('name', 'dictionary_size', 'display_name', 'K', ...
        'values', K_values, 'default_value', default_params.K, ...
        'x_scale', 'linear');
    specs(3) = struct('name', 'sparsity', 'display_name', 's', ...
        'values', sparsity_values, ...
        'default_value', default_params.sparsity, 'x_scale', 'linear');
    specs(4) = struct('name', 'aar_threshold', 'display_name', 'rho', ...
        'values', aar_values, ...
        'default_value', default_params.aar_threshold, 'x_scale', 'linear');
    specs(5) = struct('name', 'psp_threshold', 'display_name', 'eta', ...
        'values', psp_values, ...
        'default_value', default_params.psp_threshold, 'x_scale', 'linear');
end

function groups = initialize_parameter_groups(specs)
% INITIALIZE_PARAMETER_GROUPS 创建结构固定的空结果数组。
    empty_point = empty_parameter_point();
    groups = repmat(struct('parameter_name', '', 'display_name', '', ...
        'default_value', NaN, 'x_scale', '', 'points', empty_point([])), ...
        numel(specs), 1);
    for index = 1:numel(specs)
        groups(index).parameter_name = specs(index).name;
        groups(index).display_name = specs(index).display_name;
        groups(index).default_value = specs(index).default_value;
        groups(index).x_scale = specs(index).x_scale;
        groups(index).points = repmat(empty_point, numel(specs(index).values), 1);
    end
end

function point = empty_parameter_point()
% EMPTY_PARAMETER_POINT 定义JSON参数点的统一字段。
    point = struct();
    point.parameter_value = NaN;
    point.parameters = struct();
    point.summary = struct();
    point.repeats = struct([]);
    point.elapsed_seconds = NaN;
    point.reused_from_cache = false;
end

function params = set_parameter_value(default_params, parameter_name, value)
% SET_PARAMETER_VALUE 在默认参数基础上修改一个参数。
    params = default_params;
    switch parameter_name
        case 'lambda'
            params.lambda = value;
        case 'dictionary_size'
            params.K = round(value);
        case 'sparsity'
            params.sparsity = round(value);
        case 'aar_threshold'
            params.aar_threshold = value;
        case 'psp_threshold'
            params.psp_threshold = value;
        otherwise
            error('run_number_parameter_sensitivity:UnknownParameter', ...
                '未知敏感性参数：%s', parameter_name);
    end
end

function references = train_reference_dictionaries(training_data, params, seed)
% TRAIN_REFERENCE_DICTIONARIES 独立训练每个工况的K-SVD参考字典。
    rng(seed, 'twister');
    n_modes = numel(training_data);
    n_features = size(training_data{1}, 1);
    references = cell(n_modes, 1);

    for mode = 1:n_modes
        D_initial = randn(n_features, params.K);
        D_initial = normalize_dictionary(D_initial);
        if mode == 1
            iterations = params.initial_iterations;
        else
            iterations = params.current_iterations;
        end
        [references{mode}, ~] = forgetting_ksvd(training_data{mode}, ...
            D_initial, params.sparsity, iterations);
    end
end

function history = train_dgcdl_from_references(training_data, references, params)
% TRAIN_DGCDL_FROM_REFERENCES 使用固定参考字典完成AAR与PSP持续更新。
    n_modes = numel(training_data);
    history = cell(n_modes, 1);
    D_previous = references{1};
    history{1} = D_previous;

    for mode = 2:n_modes
        Y = training_data{mode};
        D_current = references{mode};

        [~, S_old, V_old] = svd(D_previous, 'econ');
        old_scores = sum(abs(V_old) .* diag(S_old)', 2);
        [~, old_order] = sort(old_scores, 'descend');
        old_energy = cumsum(old_scores(old_order)) / max(sum(old_scores), eps);
        old_count = find(old_energy >= params.aar_threshold, 1, 'first');
        unimportant_old = old_order(old_count + 1:end);

        [~, S_new, V_new] = svd(D_current, 'econ');
        new_scores = sum(abs(V_new) .* diag(S_new)', 2);
        [~, new_order] = sort(new_scores, 'descend');
        new_energy = cumsum(new_scores(new_order)) / max(sum(new_scores), eps);
        new_count = find(new_energy >= params.aar_threshold, 1, 'first');
        important_new = new_order(1:new_count);

        D_fused = D_previous;
        replace_count = min(numel(unimportant_old), numel(important_new));
        if replace_count > 0
            D_fused(:, unimportant_old(1:replace_count)) = ...
                D_current(:, important_new(1:replace_count));
        end

        X = forgetting_omp(D_fused, Y, params.sparsity);
        [U_current, S_current, ~] = svd(D_current, 'econ');
        singular_values = diag(S_current);
        cumulative_energy = cumsum(singular_values.^2) / ...
            max(sum(singular_values.^2), eps);
        locked_dimension = find(cumulative_energy >= ...
            params.psp_threshold, 1, 'first');
        U_locked = U_current(:, 1:locked_dimension);
        projector = U_locked * U_locked';

        A = params.lambda * (projector' * projector);
        B = X * X';
        C = params.lambda * (projector' * projector) * D_fused + ...
            Y * X';
        D_updated = sylvester(A, B, C);
        D_updated = normalize_dictionary(D_updated);

        history{mode} = D_updated;
        D_previous = D_updated;
    end
end

function D = normalize_dictionary(D)
% NORMALIZE_DICTIONARY 对字典原子执行安全列归一化。
    norms = vecnorm(D);
    norms(norms < 1e-12) = 1;
    D = D ./ norms;
end

function point = summarize_parameter_point(value, params, evaluation, ...
    seed_list, elapsed_seconds)
% SUMMARIZE_PARAMETER_POINT 提取终态历史保持与当前适应指标。
    final_stage = evaluation.n_modes;
    historical_modes = 1:final_stage - 1;
    n_repeats = numel(seed_list);

    historical_accuracy = evaluation.historical_accuracy(:, final_stage);
    current_accuracy = squeeze(evaluation.accuracy(:, final_stage, final_stage));
    overall_accuracy = evaluation.average_accuracy(:, final_stage);
    forgetting_rate = evaluation.forgetting_rate(:, final_stage);
    historical_fdr = squeeze(mean( ...
        evaluation.FDR(:, final_stage, historical_modes), 3, 'omitnan'));
    historical_far = squeeze(mean( ...
        evaluation.FAR(:, final_stage, historical_modes), 3, 'omitnan'));
    current_fdr = squeeze(evaluation.FDR(:, final_stage, final_stage));
    current_far = squeeze(evaluation.FAR(:, final_stage, final_stage));
    control_limit = evaluation.control_limits(:, final_stage);

    repeats = repmat(struct('repeat', 0, 'seed', 0, ...
        'historical_accuracy_pct', NaN, 'current_accuracy_pct', NaN, ...
        'overall_accuracy_pct', NaN, 'forgetting_rate_pct', NaN, ...
        'historical_fdr_pct', NaN, 'historical_far_pct', NaN, ...
        'current_fdr_pct', NaN, 'current_far_pct', NaN, ...
        'control_limit', NaN), n_repeats, 1);
    for repeat = 1:n_repeats
        repeats(repeat).repeat = repeat;
        repeats(repeat).seed = seed_list(repeat);
        repeats(repeat).historical_accuracy_pct = historical_accuracy(repeat);
        repeats(repeat).current_accuracy_pct = current_accuracy(repeat);
        repeats(repeat).overall_accuracy_pct = overall_accuracy(repeat);
        repeats(repeat).forgetting_rate_pct = forgetting_rate(repeat);
        repeats(repeat).historical_fdr_pct = historical_fdr(repeat);
        repeats(repeat).historical_far_pct = historical_far(repeat);
        repeats(repeat).current_fdr_pct = current_fdr(repeat);
        repeats(repeat).current_far_pct = current_far(repeat);
        repeats(repeat).control_limit = control_limit(repeat);
    end

    summary = struct();
    summary.historical_accuracy_mean_pct = mean(historical_accuracy, 'omitnan');
    summary.historical_accuracy_std_pct = std(historical_accuracy, 0, 'omitnan');
    summary.current_accuracy_mean_pct = mean(current_accuracy, 'omitnan');
    summary.current_accuracy_std_pct = std(current_accuracy, 0, 'omitnan');
    summary.overall_accuracy_mean_pct = mean(overall_accuracy, 'omitnan');
    summary.overall_accuracy_std_pct = std(overall_accuracy, 0, 'omitnan');
    summary.forgetting_rate_mean_pct = mean(forgetting_rate, 'omitnan');
    summary.forgetting_rate_std_pct = std(forgetting_rate, 0, 'omitnan');
    summary.historical_fdr_mean_pct = mean(historical_fdr, 'omitnan');
    summary.historical_fdr_std_pct = std(historical_fdr, 0, 'omitnan');
    summary.historical_far_mean_pct = mean(historical_far, 'omitnan');
    summary.historical_far_std_pct = std(historical_far, 0, 'omitnan');
    summary.current_fdr_mean_pct = mean(current_fdr, 'omitnan');
    summary.current_fdr_std_pct = std(current_fdr, 0, 'omitnan');
    summary.current_far_mean_pct = mean(current_far, 'omitnan');
    summary.current_far_std_pct = std(current_far, 0, 'omitnan');
    summary.control_limit_mean = mean(control_limit, 'omitnan');
    summary.control_limit_std = std(control_limit, 0, 'omitnan');

    point = empty_parameter_point();
    point.parameter_value = value;
    point.parameters = params;
    point.summary = summary;
    point.repeats = repeats;
    point.elapsed_seconds = elapsed_seconds;
    point.reused_from_cache = false;
end

function payload = initialize_payload(run_mode, data_root, seed_list, ...
    default_params, parameter_specs)
% INITIALIZE_PAYLOAD 创建可读JSON的实验说明与元数据。
    payload = struct();
    payload.description = ['五工况数值仿真DgCDL单因素参数敏感性实验。', ...
        '每个参数点均重新完成持续字典更新，并在每一阶段使用截至该阶段', ...
        '全部正常训练数据的重构残差估计99% KDE控制限。'];
    payload.result_type = 'measured_experiment';
    payload.run_mode = run_mode;
    payload.status = 'not_started';
    payload.created_at = char(datetime('now', ...
        'Format', 'yyyy-MM-dd HH:mm:ss'));
    payload.data_root = data_root;
    payload.number_of_modes = 5;
    payload.random_seeds = seed_list(:)';
    payload.number_of_repeats = numel(seed_list);
    payload.default_parameters = default_params;
    payload.parameter_design = parameter_specs;
    payload.protocol = struct( ...
        'design', 'one_factor_at_a_time', ...
        'control_limit', '99% Gaussian KDE quantile', ...
        'historical_modes_at_final_stage', 'M1-M4', ...
        'current_mode_at_final_stage', 'M5', ...
        'plot_input', 'this JSON file only');
    payload.metric_definition = struct( ...
        'historical_accuracy', ...
        '最终阶段在历史工况M1-M4上的监测准确率算术平均值', ...
        'current_accuracy', ...
        '最终阶段在当前工况M5上的监测准确率', ...
        'forgetting_rate', ...
        '历史工况历史最佳准确率与最终准确率非负差的平均值', ...
        'historical_fdr_far', ...
        '最终字典在历史工况M1-M4回测得到的平均FDR和FAR');
    payload.completed_points = 0;
    payload.total_points = 0;
    payload.elapsed_seconds = 0;
    payload.last_completed_parameter = '';
    payload.last_completed_value = [];
    payload.finished_at = '';
    payload.parameter_groups = struct([]);
end

function write_json_file(json_path, payload)
% WRITE_JSON_FILE 以UTF-8和缩进格式安全覆盖JSON检查点。
    json_text = jsonencode(payload, 'PrettyPrint', true);
    file_id = fopen(json_path, 'w', 'n', 'UTF-8');
    if file_id == -1
        error('run_number_parameter_sensitivity:JSONOpenFailed', ...
            '无法写入JSON：%s', json_path);
    end
    cleaner = onCleanup(@() fclose(file_id)); %#ok<NASGU>
    fwrite(file_id, json_text, 'char');
end
