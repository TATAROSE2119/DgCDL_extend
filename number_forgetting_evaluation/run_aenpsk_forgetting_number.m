function run_aenpsk_forgetting_number(user_options)
% RUN_AENPSK_FORGETTING_NUMBER AE-NPSK离线联合重训练遗忘率实验。
%
% 当前脚本用途：
%   在5个数值工况依次到达时，第m阶段重新访问M1...Mm全部正常训练
%   数据并从头联合训练AE-NPSK；随后回测全部已学习工况，按现有统一
%   定义计算平均监测准确率和遗忘率。本方法记为AE-NPSK (Joint)，
%   仅作为允许历史数据回放的离线参考，不满足无历史数据访问约束。
%
% 输入：
%   user_options（可选）- 覆盖AE-NPSK训练参数；
%   ../number_data/mode*_train/test_normal/test_fault.mat；
%   ../AE-NPSK/aenpsk_*.m算法函数。
%
% 输出目录：
%   ./results/
%
% 输出文件：
%   aenpsk_forgetting_results.json/.mat；
%   aenpsk_forgetting_summary.csv；
%   aenpsk_forgetting_detail.csv；
%   aenpsk_final_historical_backtest.csv。

    if nargin < 1
        user_options = struct();
    end

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    method_dir = fullfile(repo_root, 'AE-NPSK');
    data_root = fullfile(repo_root, 'number_data');
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir, method_dir);

    options = aenpsk_default_options(user_options);
    options.n_restarts = 1;
    options.normalization_mode = 'per_mode_dgcdl';
    % 遗忘率实验需要连续训练25个阶段模型，限制批量规模以降低峰值内存。
    options.batch_size = min(options.batch_size, 256);
    if ~isfield(user_options, 'verbose')
        options.verbose = false;
    end

    data = load_number_forgetting_data(data_root);
    n_modes = data.n_modes;
    seed_list = 42:46;
    n_repeats = numel(seed_list);
    confidence_level = 1 - options.alpha;

    fprintf('============================================================\n');
    fprintf('AE-NPSK (Joint)：五工况离线联合重训练遗忘率实验\n');
    fprintf('评价协议：阶段Mm联合访问M1...Mm全部正常训练数据\n');
    fprintf('重复次数：%d；每个阶段最多训练%d轮\n', ...
        n_repeats, options.max_epochs);
    fprintf('============================================================\n');

    stage_train = cell(n_modes, 1);
    stage_scales = cell(n_modes, 1);
    stage_eips = cell(n_modes, 1);
    eips_summary = repmat(struct('stage', NaN, 'n_training', NaN, ...
        'n_neighbors', NaN, 'n_centers', NaN, 'n_edge', NaN, ...
        'n_interior', NaN), n_modes, 1);

    for stage = 1:n_modes
        pooled_training = [data.train{1:stage}];
        input_scale = max(max(abs(pooled_training), [], 2) / 0.95, 1);
        stage_train{stage} = pooled_training ./ input_scale;
        stage_scales{stage} = input_scale;
        stage_eips{stage} = aenpsk_eips(stage_train{stage}, options);
        eips_summary(stage) = struct( ...
            'stage', stage, ...
            'n_training', size(stage_train{stage}, 2), ...
            'n_neighbors', stage_eips{stage}.n_neighbors, ...
            'n_centers', stage_eips{stage}.n_centers, ...
            'n_edge', numel(stage_eips{stage}.edge_indices), ...
            'n_interior', numel(stage_eips{stage}.interior_indices));
        fprintf('阶段M%d：训练样本=%d，EIPS中心=%d\n', stage, ...
            size(stage_train{stage}, 2), stage_eips{stage}.n_centers);
    end

    fdr = nan(n_repeats, n_modes, n_modes);
    far = nan(n_repeats, n_modes, n_modes);
    accuracy = nan(n_repeats, n_modes, n_modes);
    normalized_limits = ones(n_repeats, n_modes);
    H_limits = nan(n_repeats, n_modes);
    SPE_limits = nan(n_repeats, n_modes);
    H_bandwidths = nan(n_repeats, n_modes);
    SPE_bandwidths = nan(n_repeats, n_modes);
    model_histories = cell(n_repeats, n_modes);
    stage_seed_matrix = zeros(n_repeats, n_modes);

    for repeat = 1:n_repeats
        fprintf('\nAE-NPSK (Joint)重复 %d/%d，基础种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        for stage = 1:n_modes
            current_options = options;
            current_options.seed = seed_list(repeat) + 100 * (stage - 1);
            stage_seed_matrix(repeat, stage) = current_options.seed;
            fprintf('  训练阶段M%d，seed=%d...\n', ...
                stage, current_options.seed);
            model = aenpsk_fit(stage_train{stage}, current_options, ...
                stage_eips{stage});
            model.input_scale = stage_scales{stage};
            model.training_stage = stage;

            [H_train, SPE_train] = compute_statistics_batched( ...
                model, stage_train{stage}, options.batch_size);
            [H_limits(repeat, stage), H_bandwidths(repeat, stage)] = ...
                aenpsk_kde_limit(H_train, options.alpha);
            [SPE_limits(repeat, stage), SPE_bandwidths(repeat, stage)] = ...
                aenpsk_kde_limit(SPE_train, options.alpha);

            for mode = 1:stage
                normal_data = data.test_normal{mode} ./ ...
                    stage_scales{stage};
                fault_data = data.test_fault{mode} ./ ...
                    stage_scales{stage};
                [H_normal, SPE_normal] = compute_statistics_batched( ...
                    model, normal_data, options.batch_size);
                [H_fault, SPE_fault] = compute_statistics_batched( ...
                    model, fault_data, options.batch_size);

                normal_alarms = H_normal > H_limits(repeat, stage) | ...
                    SPE_normal > SPE_limits(repeat, stage);
                fault_alarms = H_fault > H_limits(repeat, stage) | ...
                    SPE_fault > SPE_limits(repeat, stage);
                far(repeat, stage, mode) = 100 * mean(normal_alarms);
                fdr(repeat, stage, mode) = 100 * mean(fault_alarms);
                accuracy(repeat, stage, mode) = 100 * ...
                    (sum(~normal_alarms) + sum(fault_alarms)) / ...
                    (numel(normal_alarms) + numel(fault_alarms));
            end

            model_histories{repeat, stage} = model;
            learned_accuracy = reshape( ...
                accuracy(repeat, stage, 1:stage), 1, []);
            fprintf(['    loss=%.6g，Hlim=%.6g，SPElim=%.6g，', ...
                '平均准确率=%.2f%%\n'], model.best_loss, ...
                H_limits(repeat, stage), SPE_limits(repeat, stage), ...
                mean(learned_accuracy));
            clear H_train SPE_train H_normal SPE_normal H_fault SPE_fault;
        end
    end

    [result, summary_table, detail_table, final_table] = ...
        assemble_forgetting_metrics('AE-NPSK (Joint)', fdr, far, ...
        accuracy, normalized_limits, confidence_level, seed_list);
    result.evaluation_description = [ ...
        'AE-NPSK在五工况数值数据上的离线联合重训练遗忘率结果。', ...
        '第m阶段重新访问M1至Mm全部正常训练数据并从头训练，', ...
        '因此仅作为允许历史数据回放的参考上界。'];
    result.monitoring_statistic = ...
        'J=max(H/H_lim,SPE/SPE_lim)，J>1报警';
    result.control_limit_details = struct( ...
        'H_limits', H_limits, 'SPE_limits', SPE_limits, ...
        'H_bandwidths', H_bandwidths, ...
        'SPE_bandwidths', SPE_bandwidths, ...
        'normalized_combined_limit', 1);
    result.algorithm_parameters = options;
    result.data_preprocessing = [ ...
        '先按各工况正常训练数据进行z-score，再按当前阶段全部正常训练', ...
        '数据缩放至tanh有效区间；所有缩放参数仅由正常训练数据确定。'];
    result.reproduction_note = [ ...
        'AE-NPSK原论文不是持续学习方法。本实验每阶段联合重训练并访问', ...
        '全部历史正常训练数据，不能用于证明无回放条件下的抗遗忘能力。'];
    result.model_histories = model_histories;
    result.input_scale_histories = stage_scales;
    result.stage_seed_matrix = stage_seed_matrix;
    result.eips_summary = eips_summary;

    save_forgetting_outputs(output_dir, 'aenpsk', result, ...
        summary_table, detail_table, final_table);
    fprintf('\nAE-NPSK (Joint)结果已保存到：%s\n', output_dir);
end

function [H_statistic, SPE] = compute_statistics_batched(model, X, batch_size)
% COMPUTE_STATISTICS_BATCHED 分批计算统计量，避免构造大型完整特征矩阵。
    n_samples = size(X, 2);
    H_statistic = zeros(1, n_samples);
    SPE = zeros(1, n_samples);
    for start_index = 1:batch_size:n_samples
        indices = start_index:min(start_index + batch_size - 1, n_samples);
        [~, ~, H_batch, SPE_batch] = ...
            aenpsk_reconstruct(model, X(:, indices));
        H_statistic(indices) = H_batch;
        SPE(indices) = SPE_batch;
    end
end
