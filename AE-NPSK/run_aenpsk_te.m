function aenpsk_te_results = run_aenpsk_te(user_options)
% RUN_AENPSK_TE 将AE-NPSK应用于与SLSSA相同的TE多工况监测实验。
%
% 当前脚本用途：
%   使用TE_data中的M1--M3正常数据联合训练AE-NPSK，并对故障01--21
%   分别计算三个工况下的FDR和FAR。报警规则与现有AE-NPSK数值实验
%   一致：H统计量或SPE任一超过各自KDE控制限即判为故障。
%
% 输入：
%   user_options（可选）- 覆盖aenpsk_default_options.m中的训练参数。
%   原始数据从以下目录加载：
%   ../TE_data/M1、../TE_data/M2、../TE_data/M3。
%
% 数据协议：
%   每个工况使用2000个正常训练样本；测试时使用前200个正常训练样本
%   以及最多1000个故障样本。删除原始数据第46、50及53:end列。该协议
%   与SLSSA/run_slssa_te.m保持一致。故障06不足1000个样本时使用全部
%   可用样本。默认对M1--M3正常训练数据进行联合标准化，并进一步缩放
%   到tanh解码器的有效范围。
%
% 输出目录：
%   当前文件夹/results/TE/。
%
% 输出文件（仅CSV，组织结构与SLSSA/results/TE一致）：
%   aenpsk_te_fdr_far.csv；
%   aenpsk_te_FDR_detail.csv；
%   aenpsk_te_FAR_detail.csv；
%   aenpsk_te_FDR_21x3.csv；
%   aenpsk_te_FAR_21x3.csv；
%   aenpsk_te_summary.csv。
%
% 输出定义：
%   默认执行options.n_restarts次随机初始化，各CSV中的FDR/FAR为这些
%   重复实验的逐故障、逐工况平均值，所有FDR/FAR均以0--1比例表示并
%   固定保留四位小数。

    if nargin < 1
        user_options = struct();
    end

    this_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(this_directory);
    data_root = fullfile(project_root, 'TE_data');
    output_root = fullfile(this_directory, 'results', 'TE');
    if exist(data_root, 'dir') ~= 7
        error('run_aenpsk_te:DataNotFound', ...
            '找不到TE_data目录：%s。', data_root);
    end
    if exist(output_root, 'dir') ~= 7
        mkdir(output_root);
    end
    addpath(this_directory);

    options = aenpsk_default_options(user_options);
    n_modes = 3;
    n_faults = 21;
    training_length = 2000;
    normal_test_length = 200;
    fault_test_length = 1000;

    raw_training_modes = cell(n_modes, 1);
    fprintf('加载TE正常训练数据（M1--M3）...\n');
    for mode_index = 1:n_modes
        variable_name = sprintf('m%dd00', mode_index);
        data_path = fullfile(data_root, sprintf('M%d', mode_index), ...
            [variable_name, '.mat']);
        raw_training_modes{mode_index} = load_te_matrix( ...
            data_path, variable_name, training_length);
        fprintf('  M%d：%d变量 x %d样本\n', mode_index, ...
            size(raw_training_modes{mode_index}, 1), ...
            size(raw_training_modes{mode_index}, 2));
    end

    [training_modes, scalers, input_scale] = fit_te_preprocessing( ...
        raw_training_modes, options.normalization_mode);
    training_all = [training_modes{:}];
    normal_test = cell(n_modes, 1);
    for mode_index = 1:n_modes
        normal_test{mode_index} = ...
            training_modes{mode_index}(:, 1:normal_test_length);
    end

    fault_test = cell(n_faults, n_modes);
    fault_sample_counts = zeros(n_faults, n_modes);
    fprintf('预加载TE故障数据（故障01--21）...\n');
    for fault_index = 1:n_faults
        for mode_index = 1:n_modes
            variable_name = sprintf('m%dd%02d', mode_index, fault_index);
            data_path = fullfile(data_root, sprintf('M%d', mode_index), ...
                [variable_name, '.mat']);
            fault_raw = load_te_matrix( ...
                data_path, variable_name, fault_test_length);
            fault_sample_counts(fault_index, mode_index) = size(fault_raw, 2);
            fault_test{fault_index, mode_index} = apply_te_preprocessing( ...
                fault_raw, scalers{mode_index}, input_scale);
        end
    end

    fprintf('执行EIPS关键样本选择（联合训练样本数=%d）...\n', ...
        size(training_all, 2));
    eips_result = aenpsk_eips(training_all, options);
    fprintf('  邻居数=%d，关键样本中心数=%d。\n', ...
        eips_result.n_neighbors, eips_result.n_centers);

    n_restarts = round(options.n_restarts);
    if n_restarts < 1
        error('run_aenpsk_te:InvalidRestarts', ...
            'options.n_restarts必须为正整数。');
    end
    fdr_by_restart = zeros(n_faults, n_modes, n_restarts);
    far_by_restart = zeros(n_faults, n_modes, n_restarts);
    h_limits = zeros(n_restarts, 1);
    spe_limits = zeros(n_restarts, 1);

    for restart_index = 1:n_restarts
        current_options = options;
        current_options.seed = options.seed + restart_index - 1;
        fprintf('\nAE-NPSK TE训练：重复%d/%d，随机种子=%d\n', ...
            restart_index, n_restarts, current_options.seed);
        model = aenpsk_fit(training_all, current_options, eips_result);
        [~, ~, h_training, spe_training] = ...
            aenpsk_reconstruct(model, training_all);
        h_limits(restart_index) = ...
            aenpsk_kde_limit(h_training, options.alpha);
        spe_limits(restart_index) = ...
            aenpsk_kde_limit(spe_training, options.alpha);

        for mode_index = 1:n_modes
            [~, ~, h_normal, spe_normal] = ...
                aenpsk_reconstruct(model, normal_test{mode_index});
            normal_alarm = h_normal > h_limits(restart_index) | ...
                spe_normal > spe_limits(restart_index);
            mode_far = mean(normal_alarm);
            far_by_restart(:, mode_index, restart_index) = mode_far;

            for fault_index = 1:n_faults
                [~, ~, h_fault, spe_fault] = aenpsk_reconstruct( ...
                    model, fault_test{fault_index, mode_index});
                fault_alarm = h_fault > h_limits(restart_index) | ...
                    spe_fault > spe_limits(restart_index);
                fdr_by_restart(fault_index, mode_index, restart_index) = ...
                    mean(fault_alarm);
            end
        end
        fprintf('  本次重复：平均FDR=%.4f，平均FAR=%.4f。\n', ...
            mean(fdr_by_restart(:, :, restart_index), 'all'), ...
            mean(far_by_restart(:, :, restart_index), 'all'));
    end

    fdr = mean(fdr_by_restart, 3);
    far = mean(far_by_restart, 3);
    export_te_csv_files(output_root, fdr, far, fault_sample_counts);

    aenpsk_te_results = struct();
    aenpsk_te_results.method = 'AE-NPSK';
    aenpsk_te_results.options = options;
    aenpsk_te_results.FDR = fdr;
    aenpsk_te_results.FAR = far;
    aenpsk_te_results.FDR_by_restart = fdr_by_restart;
    aenpsk_te_results.FAR_by_restart = far_by_restart;
    aenpsk_te_results.fault_sample_counts = fault_sample_counts;
    aenpsk_te_results.H_limits = h_limits;
    aenpsk_te_results.SPE_limits = spe_limits;
    aenpsk_te_results.average_FDR = mean(fdr, 'all');
    aenpsk_te_results.average_FAR = mean(far, 'all');
    aenpsk_te_results.training_length = training_length;
    aenpsk_te_results.normal_test_length = normal_test_length;
    aenpsk_te_results.fault_test_length = fault_test_length;
    aenpsk_te_results.output_root = output_root;

    fprintf('\nAE-NPSK TE总体结果：FDR=%.4f，FAR=%.4f。\n', ...
        aenpsk_te_results.average_FDR, aenpsk_te_results.average_FAR);
    fprintf('CSV结果已保存至：%s\n', output_root);
end

function [processed_modes, scalers, input_scale] = ...
        fit_te_preprocessing(raw_modes, normalization_mode)
% FIT_TE_PREPROCESSING 仅由正常训练数据拟合标准化及tanh输入缩放参数。
    n_modes = numel(raw_modes);
    standardized_modes = cell(n_modes, 1);
    scalers = cell(n_modes, 1);

    switch lower(string(normalization_mode))
        case "pooled"
            pooled_training = [raw_modes{:}];
            pooled_mean = mean(pooled_training, 2);
            pooled_std = std(pooled_training, 0, 2);
            pooled_std(pooled_std < 1e-8) = 1;
            for mode_index = 1:n_modes
                scalers{mode_index} = struct( ...
                    'mean', pooled_mean, 'std', pooled_std);
                standardized_modes{mode_index} = ...
                    (raw_modes{mode_index} - pooled_mean) ./ pooled_std;
            end
        case "per_mode_dgcdl"
            for mode_index = 1:n_modes
                mode_mean = mean(raw_modes{mode_index}, 2);
                mode_std = std(raw_modes{mode_index}, 0, 2);
                mode_std(mode_std < 1e-8) = 1;
                scalers{mode_index} = struct( ...
                    'mean', mode_mean, 'std', mode_std);
                standardized_modes{mode_index} = ...
                    (raw_modes{mode_index} - mode_mean) ./ mode_std;
            end
        otherwise
            error('run_aenpsk_te:UnknownNormalization', ...
                '未知归一化方式：%s。', normalization_mode);
    end

    pooled_standardized = [standardized_modes{:}];
    input_scale = max(max(abs(pooled_standardized), [], 2) / 0.95, 1);
    processed_modes = cellfun(@(matrix) matrix ./ input_scale, ...
        standardized_modes, 'UniformOutput', false);
end

function processed = apply_te_preprocessing(raw, scaler, input_scale)
% APPLY_TE_PREPROCESSING 使用正常训练数据拟合的参数处理测试数据。
    processed = ((raw - scaler.mean) ./ scaler.std) ./ input_scale;
end

function export_te_csv_files(output_root, fdr, far, fault_sample_counts)
% EXPORT_TE_CSV_FILES 按SLSSA/results/TE的表结构导出六个CSV文件。
    n_faults = size(fdr, 1);
    n_modes = size(fdr, 2);
    fault_column = repelem((1:n_faults).', n_modes);
    mode_names = arrayfun(@(index) sprintf('M%d', index), ...
        (1:n_modes).', 'UniformOutput', false);
    mode_column = repmat(mode_names, n_faults, 1);
    fdr_column = reshape(fdr.', [], 1);
    far_column = reshape(far.', [], 1);
    sample_count_column = reshape(fault_sample_counts.', [], 1);

    detail_table = table(fault_column, mode_column, sample_count_column, ...
        fdr_column, far_column, 'VariableNames', ...
        {'Fault', 'Mode', 'FaultSamples', 'FDR_AENPSK', 'FAR_AENPSK'});
    write_table_with_four_decimals(detail_table, ...
        fullfile(output_root, 'aenpsk_te_fdr_far.csv'), ...
        {'FDR_AENPSK', 'FAR_AENPSK'});

    fdr_detail_table = table(fault_column, mode_column, fdr_column, ...
        'VariableNames', {'Fault', 'Mode', 'AE_NPSK'});
    far_detail_table = table(fault_column, mode_column, far_column, ...
        'VariableNames', {'Fault', 'Mode', 'AE_NPSK'});
    write_table_with_four_decimals(fdr_detail_table, ...
        fullfile(output_root, 'aenpsk_te_FDR_detail.csv'), {'AE_NPSK'});
    write_table_with_four_decimals(far_detail_table, ...
        fullfile(output_root, 'aenpsk_te_FAR_detail.csv'), {'AE_NPSK'});

    fault_ids = (1:n_faults).';
    mode_variable_names = arrayfun(@(index) sprintf('M%d', index), ...
        1:n_modes, 'UniformOutput', false);
    fdr_21x3_table = array2table(fdr, ...
        'VariableNames', mode_variable_names);
    fdr_21x3_table = addvars(fdr_21x3_table, fault_ids, ...
        'Before', 1, 'NewVariableNames', 'Fault');
    far_21x3_table = array2table(far, ...
        'VariableNames', mode_variable_names);
    far_21x3_table = addvars(far_21x3_table, fault_ids, ...
        'Before', 1, 'NewVariableNames', 'Fault');
    write_table_with_four_decimals(fdr_21x3_table, ...
        fullfile(output_root, 'aenpsk_te_FDR_21x3.csv'), mode_variable_names);
    write_table_with_four_decimals(far_21x3_table, ...
        fullfile(output_root, 'aenpsk_te_FAR_21x3.csv'), mode_variable_names);

    summary_table = table({'AE-NPSK'}, mean(fdr, 'all'), ...
        std(fdr, 0, 'all'), mean(far, 'all'), std(far, 0, 'all'), ...
        'VariableNames', {'Method', 'Average_FDR', 'Std_FDR', ...
        'Average_FAR', 'Std_FAR'});
    write_table_with_four_decimals(summary_table, ...
        fullfile(output_root, 'aenpsk_te_summary.csv'), ...
        {'Average_FDR', 'Std_FDR', 'Average_FAR', 'Std_FAR'});
end

function write_table_with_four_decimals(input_table, output_path, variable_names)
% WRITE_TABLE_WITH_FOUR_DECIMALS 将指定指标固定写为四位小数。
    output_table = input_table;
    for variable_index = 1:numel(variable_names)
        variable_name = variable_names{variable_index};
        output_table.(variable_name) = compose('%.4f', ...
            input_table.(variable_name));
    end
    writetable(output_table, output_path);
end

function matrix = load_te_matrix(path, variable_name, maximum_length)
% LOAD_TE_MATRIX 加载TE矩阵、删除指定变量并转换为“变量 x 样本”。
    if exist(path, 'file') ~= 2
        error('run_aenpsk_te:FileNotFound', '缺少数据文件：%s。', path);
    end
    contents = load(path, variable_name);
    if ~isfield(contents, variable_name)
        error('run_aenpsk_te:VariableNotFound', ...
            '文件%s中缺少变量%s。', path, variable_name);
    end
    matrix_by_sample = double(contents.(variable_name));
    if size(matrix_by_sample, 2) < 50
        error('run_aenpsk_te:UnexpectedDimension', ...
            'TE矩阵%s的变量数少于50。', path);
    end
    columns_to_remove = [46, 50, 53:size(matrix_by_sample, 2)];
    matrix_by_sample(:, columns_to_remove) = [];
    length_to_use = min(maximum_length, size(matrix_by_sample, 1));
    if length_to_use < maximum_length
        warning('run_aenpsk_te:ShortSequence', ...
            '%s仅有%d个样本，将使用全部样本而不是请求的%d个。', ...
            path, size(matrix_by_sample, 1), maximum_length);
    end
    matrix = matrix_by_sample(1:length_to_use, :).';
end
