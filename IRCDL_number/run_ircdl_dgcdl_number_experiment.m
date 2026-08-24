function result = run_ircdl_dgcdl_number_experiment(user_options)
% RUN_IRCDL_DGCDL_NUMBER_EXPERIMENT 在DgCDL数值数据上运行IRCDL。
%
% 当前脚本用途：
%   将IRCDL作为DgCDL的对比方法，严格使用DgCDL_number实验中的同一
%   五工况数据、逐工况标准化、测试样本排列和KDE置信水平。5个工况
%   按M1至M5依次训练，最终使用IRCDL前缀工况选择与nRE统计量监测。
%
% 输入：
%   user_options - 可选IRCDL参数结构体；默认K=16、s=3、初始秩3、
%   增量秩1、随机种子42，与DgCDL_number的K和s保持一致。
%   数据从../number_data/mode*_train.mat、mode*_test_normal.mat和
%   mode*_test_fault.mat加载。
%
% 输出目录：
%   ./results/
%
% 输出文件：
%   ircdl_number_monitoring_results.json（绘图脚本直接读取）；
%   ircdl_number_monitoring_results.mat（含完整阶段模型）；
%   ircdl_number_FDR_FAR_summary.csv和ircdl_number_mode_summary.csv。

    if nargin < 1 || isempty(user_options)
        user_options = struct();
    end
    if ~isstruct(user_options) || ~isscalar(user_options)
        error('run_ircdl_dgcdl_number_experiment:InvalidOptions', ...
            'user_options必须是标量结构体。');
    end

    this_dir = fileparts(mfilename('fullpath'));
    project_root = fileparts(this_dir);
    data_root = fullfile(project_root, 'number_data');
    method_root = fullfile(project_root, 'IRCDL');
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir, method_root);
    if ~isfolder(data_root)
        error('run_ircdl_dgcdl_number_experiment:MissingData', ...
            '未找到DgCDL数值数据目录：%s', data_root);
    end
    if ~isfolder(output_dir)
        mkdir(output_dir);
    end

    defaults = struct( ...
        'dictionary_size', 16, ...
        'sparsity', 3, ...
        'initial_rank', 3, ...
        'incremental_rank', 1, ...
        'initial_ksvd_iterations', 50, ...
        'incremental_ksvd_iterations', 30, ...
        'ksvd_restarts', 1, ...
        'weight_max_iterations', 6, ...
        'weight_tolerance', 1e-5, ...
        'weight_ridge', 1e-8, ...
        'weight_cap', 1e6, ...
        'offline_weight_ridge', 1e-8, ...
        'mode_threshold_scale', 1.05, ...
        'confidence', 0.99, ...
        'random_seed', 42, ...
        'verbose', true);
    option_names = fieldnames(user_options);
    for index = 1:numel(option_names)
        defaults.(option_names{index}) = user_options.(option_names{index});
    end
    options = ircdl_default_options(defaults);

    fprintf('\n========== IRCDL on DgCDL_number Dataset ==========\n');
    fprintf(['数据预处理：与DgCDL_number一致，使用各工况训练均值和', ...
        '标准差分别标准化。\n']);
    fprintf('参数：K=%d，s=%d，初始秩=%d，增量秩=%d，置信水平=%.2f\n', ...
        options.dictionary_size, options.sparsity, options.initial_rank, ...
        options.incremental_rank, options.confidence);

    data = load_dgcdl_number_data(data_root);
    [stage_models, training_details] = ...
        ircdl_fit_sequence(data.train, options);
    final_model = stage_models{end};

    all_normalized_error = [];
    all_selected_mode = [];
    all_labels = [];
    all_true_modes = [];
    mode_boundaries = zeros(data.n_modes, 1);
    fdr_by_mode = zeros(1, data.n_modes);
    far_by_mode = zeros(1, data.n_modes);
    accuracy_by_mode = zeros(1, data.n_modes);

    for mode = 1:data.n_modes
        normal_monitoring = ircdl_monitor( ...
            final_model, data.test_normal{mode});
        fault_monitoring = ircdl_monitor( ...
            final_model, data.test_fault{mode});

        normal_count = numel(normal_monitoring.alarm);
        fault_count = numel(fault_monitoring.alarm);
        fdr_by_mode(mode) = mean(fault_monitoring.alarm) * 100;
        far_by_mode(mode) = mean(normal_monitoring.alarm) * 100;
        accuracy_by_mode(mode) = ...
            (sum(~normal_monitoring.alarm) + ...
            sum(fault_monitoring.alarm)) / ...
            (normal_count + fault_count) * 100;

        all_normalized_error = [all_normalized_error, ...
            normal_monitoring.normalized_error, ...
            fault_monitoring.normalized_error]; %#ok<AGROW>
        all_selected_mode = [all_selected_mode, ...
            normal_monitoring.selected_mode, ...
            fault_monitoring.selected_mode]; %#ok<AGROW>
        all_labels = [all_labels, zeros(1, normal_count), ...
            ones(1, fault_count)]; %#ok<AGROW>
        all_true_modes = [all_true_modes, ...
            mode * ones(1, normal_count + fault_count)]; %#ok<AGROW>
        mode_boundaries(mode) = numel(all_labels);

        fprintf('M%d：FDR=%.2f%%，FAR=%.2f%%，准确率=%.2f%%\n', ...
            mode, fdr_by_mode(mode), far_by_mode(mode), ...
            accuracy_by_mode(mode));
    end

    fault_index = all_labels == 1;
    normal_index = ~fault_index;
    overall_fdr = mean(all_normalized_error(fault_index) > 1) * 100;
    overall_far = mean(all_normalized_error(normal_index) > 1) * 100;
    overall_accuracy = (sum(all_normalized_error(normal_index) <= 1) + ...
        sum(all_normalized_error(fault_index) > 1)) / ...
        numel(all_labels) * 100;

    result = struct();
    result.method = 'IRCDL';
    result.dataset = 'DgCDL_number five-mode numerical dataset';
    result.preprocessing = [ ...
        'Each mode is standardized using its own normal training mean ', ...
        'and standard deviation, identical to DgCDL_number.'];
    result.algorithm_parameters = rmfield(options, 'verbose');
    result.monitoring_statistic = ...
        'nRE = selected reconstruction error / selected component limit';
    result.control_limit = 1;
    result.component_control_limits = final_model.component_limits;
    result.mode_identification_threshold = ...
        final_model.mode_identification_threshold;
    result.FDR_pct = overall_fdr;
    result.FAR_pct = overall_far;
    result.accuracy_pct = overall_accuracy;
    result.FDR_by_mode_pct = fdr_by_mode;
    result.FAR_by_mode_pct = far_by_mode;
    result.accuracy_by_mode_pct = accuracy_by_mode;
    result.n_normal = sum(normal_index);
    result.n_fault = sum(fault_index);
    result.mode_boundaries = mode_boundaries(:)';
    result.labels = all_labels;
    result.true_modes = all_true_modes;
    result.selected_modes = all_selected_mode;
    result.statistics_nRE = all_normalized_error;
    result.comparability_note = [ ...
        'K=16 and s=3 match DgCDL_number. The five generated batches ', ...
        'share the same process distribution; therefore selected mode ', ...
        'labels are recorded but not used as a mode-identification ', ...
        'benchmark. Fault monitoring still follows native IRCDL nRE.'];

    mat_result = result;
    mat_result.stage_models = stage_models;
    mat_result.training_details = training_details;
    mat_result.normalization_mean = data.mu;
    mat_result.normalization_standard_deviation = data.sigma;
    save(fullfile(output_dir, ...
        'ircdl_number_monitoring_results.mat'), 'mat_result', '-v7.3');
    write_json(fullfile(output_dir, ...
        'ircdl_number_monitoring_results.json'), result);
    write_tables(output_dir, result);

    fprintf('\nIRCDL总体结果：FDR=%.2f%%，FAR=%.2f%%，准确率=%.2f%%\n', ...
        overall_fdr, overall_far, overall_accuracy);
    fprintf('结果已保存到：%s\n', output_dir);
end

function data = load_dgcdl_number_data(data_root)
% 完全复用DgCDL_number的逐工况标准化规则。
    n_modes = 5;
    data = struct();
    data.n_modes = n_modes;
    data.train = cell(n_modes, 1);
    data.test_normal = cell(n_modes, 1);
    data.test_fault = cell(n_modes, 1);
    data.mu = cell(n_modes, 1);
    data.sigma = cell(n_modes, 1);
    for mode = 1:n_modes
        [data.train{mode}, data.mu{mode}, data.sigma{mode}] = ...
            load_with_training_statistics(fullfile(data_root, ...
            sprintf('mode%d_train.mat', mode)));
        data.test_normal{mode} = load_with_fixed_statistics( ...
            fullfile(data_root, sprintf('mode%d_test_normal.mat', mode)), ...
            data.mu{mode}, data.sigma{mode});
        data.test_fault{mode} = load_with_fixed_statistics( ...
            fullfile(data_root, sprintf('mode%d_test_fault.mat', mode)), ...
            data.mu{mode}, data.sigma{mode});
    end
end

function [normalized, mu, sigma] = load_with_training_statistics(path)
    samples = load_first_numeric_matrix(path);
    mu = mean(samples, 2);
    sigma = std(samples, 0, 2);
    sigma(sigma < 1e-8) = 1e-8;
    normalized = (samples - mu) ./ sigma;
end

function normalized = load_with_fixed_statistics(path, mu, sigma)
    samples = load_first_numeric_matrix(path);
    normalized = (samples - mu) ./ sigma;
end

function samples = load_first_numeric_matrix(path)
    if ~isfile(path)
        error('run_ircdl_dgcdl_number_experiment:MissingFile', ...
            '缺少数据文件：%s', path);
    end
    loaded = load(path);
    names = fieldnames(loaded);
    samples = [];
    for index = 1:numel(names)
        candidate = loaded.(names{index});
        if isnumeric(candidate) && ismatrix(candidate) && ~isempty(candidate)
            samples = candidate;
            break;
        end
    end
    if isempty(samples)
        error('run_ircdl_dgcdl_number_experiment:NoNumericMatrix', ...
            '文件中没有数值矩阵：%s', path);
    end
    if size(samples, 1) > size(samples, 2)
        samples = samples';
    end
end

function write_tables(output_dir, result)
    summary = table({result.method}', result.FDR_pct / 100, ...
        result.FAR_pct / 100, result.accuracy_pct / 100, ...
        result.n_normal, result.n_fault, ...
        'VariableNames', {'Method', 'FDR', 'FAR', 'Accuracy', ...
        'N_normal', 'N_fault'});
    writetable(summary, fullfile(output_dir, ...
        'ircdl_number_FDR_FAR_summary.csv'));

    mode = (1:numel(result.FDR_by_mode_pct))';
    mode_summary = table(mode, result.FDR_by_mode_pct(:), ...
        result.FAR_by_mode_pct(:), result.accuracy_by_mode_pct(:), ...
        'VariableNames', {'Mode', 'FDR_pct', 'FAR_pct', 'Accuracy_pct'});
    writetable(mode_summary, fullfile(output_dir, ...
        'ircdl_number_mode_summary.csv'));
end

function write_json(path, value)
    encoded = jsonencode(value, 'PrettyPrint', true);
    file_id = fopen(path, 'w', 'n', 'UTF-8');
    if file_id < 0
        error('run_ircdl_dgcdl_number_experiment:CannotWriteJson', ...
            '无法写入JSON：%s', path);
    end
    cleanup = onCleanup(@() fclose(file_id));
    fwrite(file_id, encoded, 'char');
end
