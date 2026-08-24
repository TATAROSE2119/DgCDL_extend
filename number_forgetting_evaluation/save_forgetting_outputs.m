function save_forgetting_outputs(output_dir, file_prefix, result, ...
    summary_table, detail_table, final_table)
% SAVE_FORGETTING_OUTPUTS 保存单种方法的遗忘率评估结果。
%
% 当前文件用途：
%   将一种方法的完整MAT结果、阶段汇总表、逐重复详细表和最终历史
%   工况回测表统一保存到新实验目录的results文件夹。
%
% 输入：
%   output_dir   - 输出目录；
%   file_prefix  - 文件名前缀，例如ealdl；
%   result       - 完整结果结构体；
%   summary_table、detail_table、final_table - 三类结果表。
%
% 输出文件：
%   <prefix>_forgetting_results.json（便于人工阅读的主要结果）
%   <prefix>_forgetting_results.mat（保留字典等模型变量的内部缓存）
%   <prefix>_forgetting_summary.csv
%   <prefix>_forgetting_detail.csv
%   <prefix>_final_historical_backtest.csv

    if ~isfolder(output_dir)
        mkdir(output_dir);
    end

    save(fullfile(output_dir, ...
        sprintf('%s_forgetting_results.mat', file_prefix)), 'result');
    writetable(summary_table, fullfile(output_dir, ...
        sprintf('%s_forgetting_summary.csv', file_prefix)));
    writetable(detail_table, fullfile(output_dir, ...
        sprintf('%s_forgetting_detail.csv', file_prefix)));
    writetable(final_table, fullfile(output_dir, ...
        sprintf('%s_final_historical_backtest.csv', file_prefix)));

    % JSON仅保存便于核查的评估结果，不写入体积较大且不便阅读的
    % dictionary_histories与归一化数组；完整模型变量仍保存在MAT缓存中。
    json_result = struct();
    if isfield(result, 'evaluation_description')
        json_result.description = result.evaluation_description;
    else
        json_result.description = [ ...
            '五工况数值仿真数据的持续学习遗忘率评估结果。', ...
            '每个阶段均使用当前字典重新计算截至该阶段全部正常训练数据', ...
            '的残差，并采用99% KDE控制限回测已学习工况。'];
    end
    json_result.method = result.method;
    json_result.number_of_modes = result.n_modes;
    json_result.number_of_repeats = result.n_repeats;
    json_result.random_seeds = result.seed_list;
    if isfield(result, 'sparsity')
        json_result.evaluation_sparsity = result.sparsity;
    end
    json_result.control_limit_confidence = result.confidence_level;
    if isfield(result, 'algorithm_parameters')
        json_result.algorithm_parameters = result.algorithm_parameters;
    end
    if isfield(result, 'monitoring_statistic')
        json_result.monitoring_statistic = result.monitoring_statistic;
    end
    if isfield(result, 'control_limit_details')
        json_result.control_limit_details = result.control_limit_details;
    end
    if isfield(result, 'valid_sample_policy')
        json_result.valid_sample_policy = result.valid_sample_policy;
    end
    if isfield(result, 'reproduction_note')
        json_result.reproduction_note = result.reproduction_note;
    end
    if isfield(result, 'mode_identification_accuracy_mean')
        json_result.mode_identification_accuracy_mean = ...
            result.mode_identification_accuracy_mean;
    end
    if isfield(result, 'data_preprocessing')
        json_result.data_preprocessing = result.data_preprocessing;
    end
    json_result.metric_definition = struct( ...
        'accuracy', '正常样本与故障样本的总体正确分类百分比', ...
        'forgetting', ...
        '历史最佳监测准确率减去当前准确率，并截断为非负值', ...
        'average_forgetting_rate', ...
        '当前阶段全部历史工况遗忘量的算术平均值');
    json_result.stage_summary = table2struct(summary_table);
    json_result.repeated_stage_mode_metrics = table2struct(detail_table);
    json_result.final_historical_backtest = table2struct(final_table);
    if isfield(result, 'model_histories')
        json_result.mat_cache_note = [ ...
            '同名MAT文件保存完整指标和阶段模型历史；', ...
            '绘图与论文结果核查可直接查看本JSON文件。'];
    else
        json_result.mat_cache_note = [ ...
            '同名MAT文件仅作为MATLAB绘图和字典历史复现缓存；', ...
            '论文结果核查可直接查看本JSON文件。'];
    end

    json_text = jsonencode(json_result, 'PrettyPrint', true);
    json_path = fullfile(output_dir, ...
        sprintf('%s_forgetting_results.json', file_prefix));
    file_id = fopen(json_path, 'w', 'n', 'UTF-8');
    if file_id < 0
        error('save_forgetting_outputs:CannotOpenJSON', ...
            '无法创建JSON文件：%s', json_path);
    end
    cleanup = onCleanup(@() fclose(file_id));
    fwrite(file_id, json_text, 'char');
end
