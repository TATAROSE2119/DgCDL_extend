function result = run_ircdl_number_reproduction(user_options)
% RUN_IRCDL_NUMBER_REPRODUCTION 复现IRCDL论文数值仿真实验。
%
% 当前脚本用途：
%   按论文表I生成4个工况，依次执行IRCDL低秩初始化、增量更新、
%   自适应权重、工况识别和nRE监测；默认以数据种子42--46完成5次
%   独立重复实验，并计算FDR、FAR、监测准确率和遗忘率。K-SVD初始
%   字典使用固定种子42，以落实论文“相同实验条件”的表述。
%
% 输入：
%   user_options - 可选结构体。seed_list可覆盖数据重复种子，其余字段
%   可覆盖IRCDL算法参数；random_seed控制固定算法初始化。默认采用
%   K=80、稀疏度4、初始秩3、增量秩1和算法初始化种子42。
%
% 输入来源：
%   数据由同目录generate_ircdl_paper_number_data.m按论文表I生成；
%   算法函数从../IRCDL/加载。
%
% 输出目录：
%   ./results/
%
% 输出文件：
%   ircdl_number_reproduction_results.json（绘图直接读取、可人工修改）；
%   ircdl_number_reproduction_results.mat（完整模型和中间量）；
%   ircdl_number_stage_summary.csv、ircdl_number_final_modes.csv；
%   ircdl_number_mode_identification.csv。

    if nargin < 1 || isempty(user_options)
        user_options = struct();
    end
    if ~isstruct(user_options) || ~isscalar(user_options)
        error('run_ircdl_number_reproduction:InvalidOptions', ...
            'user_options必须是标量结构体。');
    end

    this_dir = fileparts(mfilename('fullpath'));
    project_root = fileparts(this_dir);
    method_dir = fullfile(project_root, 'IRCDL');
    output_dir = fullfile(this_dir, 'results');
    canonical_data_dir = fullfile(this_dir, 'paper_number_data');
    addpath(this_dir, method_dir);
    if ~isfolder(output_dir)
        mkdir(output_dir);
    end

    if isfield(user_options, 'seed_list')
        seed_list = user_options.seed_list(:)';
        algorithm_user_options = rmfield(user_options, 'seed_list');
    else
        seed_list = 42:46;
        algorithm_user_options = user_options;
    end
    validateattributes(seed_list, {'numeric'}, ...
        {'vector', 'integer', 'nonnegative', 'finite', 'nonempty'});
    base_options = ircdl_default_options(algorithm_user_options);

    n_repeats = numel(seed_list);
    n_modes = 4;
    fdr = nan(n_repeats, n_modes, n_modes);
    far = nan(n_repeats, n_modes, n_modes);
    accuracy = nan(n_repeats, n_modes, n_modes);
    mode_identification_accuracy = nan(n_repeats, n_modes, n_modes);
    control_limits = nan(n_repeats, n_modes);
    identification_thresholds = nan(n_repeats, n_modes);
    model_histories = cell(n_repeats, n_modes);
    training_details = cell(n_repeats, 1);
    first_repeat_trace = struct();
    data_parameters = struct();

    fprintf('\n========== IRCDL论文数值仿真复现 ==========%s', newline);
    fprintf('重复次数：%d；数据随机种子：', n_repeats);
    fprintf('%d ', seed_list);
    fprintf('\nK=%d，稀疏度=%d，初始秩=%d，增量秩=%d\n', ...
        base_options.dictionary_size, base_options.sparsity, ...
        base_options.initial_rank, base_options.incremental_rank);

    for repeat = 1:n_repeats
        fprintf('\n重复 %d/%d，随机种子%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        if repeat == 1
            data = generate_ircdl_paper_number_data( ...
                seed_list(repeat), canonical_data_dir);
            data_parameters = data.parameters;
        else
            data = generate_ircdl_paper_number_data(seed_list(repeat), '');
        end

        current_options = base_options;
        [stage_models, current_training_details] = ...
            ircdl_fit_sequence(data.train, current_options);
        model_histories(repeat, :) = stage_models(:)';
        training_details{repeat} = current_training_details;
        final_model = stage_models{end};
        control_limits(repeat, :) = final_model.component_limits;
        for stage = 1:n_modes
            identification_thresholds(repeat, stage) = ...
                stage_models{stage}.mode_identification_threshold;
        end

        % 历史前缀模型保持冻结，因此每个“前缀模型-被测工况”的残差
        % 只计算一次，各学习阶段通过截取相应前缀得到完全等价的结果。
        normal_residual_cache = cell(n_modes, n_modes);
        fault_residual_cache = cell(n_modes, n_modes);
        for candidate_mode = 1:n_modes
            component = final_model.component_models{candidate_mode};
            for evaluated_mode = 1:n_modes
                normal_residual_cache{candidate_mode, evaluated_mode} = ...
                    ircdl_adaptive_reconstruct(component, ...
                    data.test_normal{evaluated_mode}, current_options);
                fault_residual_cache{candidate_mode, evaluated_mode} = ...
                    ircdl_adaptive_reconstruct(component, ...
                    data.test_fault{evaluated_mode}, current_options);
            end
        end

        for stage = 1:n_modes
            stage_limits = control_limits(repeat, 1:stage);
            stage_threshold = identification_thresholds(repeat, stage);
            for evaluated_mode = 1:n_modes
                normal_matrix = cell2mat(reshape( ...
                    normal_residual_cache(1:stage, evaluated_mode), [], 1));
                fault_matrix = cell2mat(reshape( ...
                    fault_residual_cache(1:stage, evaluated_mode), [], 1));
                normal_monitoring = monitor_cached_residuals( ...
                    normal_matrix, stage_limits, stage_threshold);
                fault_monitoring = monitor_cached_residuals( ...
                    fault_matrix, stage_limits, stage_threshold);

                far(repeat, stage, evaluated_mode) = ...
                    mean(normal_monitoring.alarm) * 100;
                fdr(repeat, stage, evaluated_mode) = ...
                    mean(fault_monitoring.alarm) * 100;
                accuracy(repeat, stage, evaluated_mode) = ...
                    (sum(~normal_monitoring.alarm) + ...
                    sum(fault_monitoring.alarm)) / ...
                    (numel(normal_monitoring.alarm) + ...
                    numel(fault_monitoring.alarm)) * 100;
                mode_identification_accuracy(repeat, stage, evaluated_mode) = ...
                    mean(normal_monitoring.selected_mode == ...
                    evaluated_mode) * 100;

                if repeat == 1 && stage == n_modes
                    first_repeat_trace = append_trace(first_repeat_trace, ...
                        evaluated_mode, normal_monitoring, fault_monitoring);
                end
            end
            fprintf('  阶段A%d：全部4工况平均准确率=%.3f%%\n', ...
                stage, mean(accuracy(repeat, stage, :), 'all'));
        end
    end

    average_accuracy_all_modes = squeeze(mean(accuracy, 3));
    average_accuracy_learned_modes = nan(n_repeats, n_modes);
    forgetting_by_mode = nan(n_repeats, n_modes, n_modes);
    forgetting_rate = nan(n_repeats, n_modes);
    for repeat = 1:n_repeats
        for stage = 1:n_modes
            average_accuracy_learned_modes(repeat, stage) = ...
                mean(accuracy(repeat, stage, 1:stage), 3);
            if stage < 2
                continue;
            end
            stage_forgetting = zeros(1, stage - 1);
            for mode = 1:stage-1
                previous_accuracy = reshape( ...
                    accuracy(repeat, mode:stage-1, mode), 1, []);
                stage_forgetting(mode) = max(0, ...
                    max(previous_accuracy) - accuracy(repeat, stage, mode));
                forgetting_by_mode(repeat, stage, mode) = ...
                    stage_forgetting(mode);
            end
            forgetting_rate(repeat, stage) = mean(stage_forgetting);
        end
    end

    result = struct();
    result.method = 'IRCDL';
    result.experiment = 'Paper numerical simulation reproduction';
    result.seed_list = seed_list;
    result.data_seed_list = seed_list;
    result.algorithm_initialization_seed = base_options.random_seed;
    result.n_repeats = n_repeats;
    result.n_modes = n_modes;
    result.algorithm_parameters = remove_runtime_fields(base_options);
    result.data_parameterization = [ ...
        'Table I: U(a,b) uses interval bounds; N(mu,sigma) uses ', ...
        'standard deviation sigma.'];
    result.data_parameters = data_parameters;
    result.FDR_pct = fdr;
    result.FAR_pct = far;
    result.accuracy_pct = accuracy;
    result.mode_identification_accuracy_pct = ...
        mode_identification_accuracy;
    result.component_control_limits = control_limits;
    result.mode_identification_thresholds = identification_thresholds;
    result.average_accuracy_all_modes_pct = average_accuracy_all_modes;
    result.average_accuracy_all_modes_mean_pct = ...
        mean(average_accuracy_all_modes, 1);
    result.average_accuracy_all_modes_std_pct = ...
        std(average_accuracy_all_modes, 0, 1);
    result.average_accuracy_learned_modes_pct = ...
        average_accuracy_learned_modes;
    result.average_accuracy_learned_modes_mean_pct = ...
        mean(average_accuracy_learned_modes, 1);
    result.forgetting_by_mode_pct = forgetting_by_mode;
    result.forgetting_rate_pct = forgetting_rate;
    result.forgetting_rate_mean_pct = ...
        mean(forgetting_rate, 1, 'omitnan');
    result.forgetting_rate_std_pct = ...
        std(forgetting_rate, 0, 1, 'omitnan');
    result.final_FDR_mean_by_mode_pct = ...
        squeeze(mean(fdr(:, n_modes, :), 1))';
    result.final_FAR_mean_by_mode_pct = ...
        squeeze(mean(far(:, n_modes, :), 1))';
    result.final_accuracy_mean_by_mode_pct = ...
        squeeze(mean(accuracy(:, n_modes, :), 1))';
    result.final_mode_identification_mean_by_mode_pct = ...
        squeeze(mean(mode_identification_accuracy(:, n_modes, :), 1))';
    result.final_overall_FDR_mean_pct = ...
        mean(result.final_FDR_mean_by_mode_pct);
    result.final_overall_FAR_mean_pct = ...
        mean(result.final_FAR_mean_by_mode_pct);
    result.final_overall_accuracy_mean_pct = ...
        mean(result.final_accuracy_mean_by_mode_pct);
    result.final_overall_mode_identification_mean_pct = ...
        mean(result.final_mode_identification_mean_by_mode_pct);
    result.paper_reference = struct( ...
        'average_accuracy_mean_pct', [62.45, 74.89, 87.36, 99.80], ...
        'forgetting_rate_mean_pct', [NaN, 0, 0, 0], ...
        'final_FDR_pct', 100, ...
        'final_FAR_pct', 0.85, ...
        'final_accuracy_pct', 99.80, ...
        'final_mode_identification_accuracy_pct', 100);
    result.first_repeat_plot_trace = first_repeat_trace;
    result.reproduction_note = [ ...
        'Five independent data repetitions (seeds 42--46) with a ', ...
        'fixed algorithm initialization seed recorded above. ', ...
        'Paper-specified K=80, T=4, ', ...
        'initial rank=3, incremental rank=1 and confidence=0.99 are ', ...
        'used. Undisclosed iteration/tolerance settings are recorded ', ...
        'in algorithm_parameters.'];

    mat_result = result;
    mat_result.model_histories = model_histories;
    mat_result.training_details = training_details;
    save(fullfile(output_dir, ...
        'ircdl_number_reproduction_results.mat'), 'mat_result', '-v7.3');
    write_json(fullfile(output_dir, ...
        'ircdl_number_reproduction_results.json'), result);
    write_result_tables(output_dir, result);

    fprintf('\nIRCDL论文数值实验已完成。\n');
    fprintf('最终FDR=%.3f%%，FAR=%.3f%%，平均准确率=%.3f%%，', ...
        result.final_overall_FDR_mean_pct, ...
        result.final_overall_FAR_mean_pct, ...
        result.final_overall_accuracy_mean_pct);
    fprintf('正常样本工况识别率=%.3f%%。\n', ...
        result.final_overall_mode_identification_mean_pct);
    fprintf('结果目录：%s\n', output_dir);
end

function monitoring = monitor_cached_residuals( ...
    residual_matrix, component_limits, identification_threshold)
% 使用缓存残差执行论文式(20)和式(25)。
    n_samples = size(residual_matrix, 2);
    selected_mode = zeros(1, n_samples);
    normalized_error = zeros(1, n_samples);
    alarm = false(1, n_samples);
    for sample = 1:n_samples
        selected = find(residual_matrix(:, sample) <= ...
            identification_threshold, 1, 'first');
        if isempty(selected)
            [~, selected] = min(residual_matrix(:, sample));
        end
        selected_mode(sample) = selected;
        normalized_error(sample) = residual_matrix(selected, sample) / ...
            max(component_limits(selected), eps);
        alarm(sample) = normalized_error(sample) > 1;
    end
    monitoring.selected_mode = selected_mode;
    monitoring.normalized_error = normalized_error;
    monitoring.alarm = alarm;
end

function trace = append_trace(trace, mode, normal_monitoring, fault_monitoring)
    if ~isfield(trace, 'monitoring_nRE')
        trace.monitoring_nRE = [];
        trace.monitoring_is_fault = [];
        trace.monitoring_true_mode = [];
        trace.monitoring_selected_mode = [];
        trace.normal_selected_mode = [];
        trace.normal_true_mode = [];
    end
    n_normal = numel(normal_monitoring.normalized_error);
    n_fault = numel(fault_monitoring.normalized_error);
    trace.monitoring_nRE = [trace.monitoring_nRE, ...
        normal_monitoring.normalized_error, ...
        fault_monitoring.normalized_error];
    trace.monitoring_is_fault = [trace.monitoring_is_fault, ...
        false(1, n_normal), true(1, n_fault)];
    trace.monitoring_true_mode = [trace.monitoring_true_mode, ...
        mode * ones(1, n_normal + n_fault)];
    trace.monitoring_selected_mode = [trace.monitoring_selected_mode, ...
        normal_monitoring.selected_mode, fault_monitoring.selected_mode];
    trace.normal_selected_mode = [trace.normal_selected_mode, ...
        normal_monitoring.selected_mode];
    trace.normal_true_mode = [trace.normal_true_mode, ...
        mode * ones(1, n_normal)];
end

function options = remove_runtime_fields(options)
    removable = intersect({'random_seed', 'verbose'}, fieldnames(options));
    options = rmfield(options, removable);
end

function write_result_tables(output_dir, result)
    stage = (1:result.n_modes)';
    stage_table = table(stage, ...
        result.average_accuracy_all_modes_mean_pct(:), ...
        result.average_accuracy_all_modes_std_pct(:), ...
        result.average_accuracy_learned_modes_mean_pct(:), ...
        result.forgetting_rate_mean_pct(:), ...
        result.forgetting_rate_std_pct(:), ...
        result.paper_reference.average_accuracy_mean_pct(:), ...
        'VariableNames', {'Stage', 'AllModesAccuracyMean_pct', ...
        'AllModesAccuracyStd_pct', 'LearnedModesAccuracyMean_pct', ...
        'ForgettingRateMean_pct', 'ForgettingRateStd_pct', ...
        'PaperAccuracyMean_pct'});
    writetable(stage_table, fullfile(output_dir, ...
        'ircdl_number_stage_summary.csv'));

    mode = (1:result.n_modes)';
    final_table = table(mode, result.final_FDR_mean_by_mode_pct(:), ...
        result.final_FAR_mean_by_mode_pct(:), ...
        result.final_accuracy_mean_by_mode_pct(:), ...
        'VariableNames', {'Mode', 'FDRMean_pct', 'FARMean_pct', ...
        'AccuracyMean_pct'});
    writetable(final_table, fullfile(output_dir, ...
        'ircdl_number_final_modes.csv'));

    mode_id_table = table(mode, ...
        result.final_mode_identification_mean_by_mode_pct(:), ...
        'VariableNames', {'Mode', ...
        'NormalModeIdentificationAccuracyMean_pct'});
    writetable(mode_id_table, fullfile(output_dir, ...
        'ircdl_number_mode_identification.csv'));
end

function write_json(path, value)
    encoded = jsonencode(value, 'PrettyPrint', true);
    file_id = fopen(path, 'w', 'n', 'UTF-8');
    if file_id < 0
        error('run_ircdl_number_reproduction:CannotWriteJson', ...
            '无法写入JSON文件：%s', path);
    end
    cleanup = onCleanup(@() fclose(file_id));
    fwrite(file_id, encoded, 'char');
end
