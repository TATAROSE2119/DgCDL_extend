function run_mnsdipca_forgetting_number()
% RUN_MNSDIPCA_FORGETTING_NUMBER MNSDiPCA数值数据遗忘率评估。
%
% 当前脚本用途：
%   在5工况number_data上按M1至M5依次训练MNSDiPCA，并在每个学习
%   阶段结束后，使用截至该阶段的全部正常训练数据重新计算T_phi^2
%   与T_c^2控制限，再回测已经学习的正常/故障测试集，计算监测准确率
%   和总体遗忘率。报警规则为T_phi^2或T_c^2任一统计量超过控制限。
%
% 输入：
%   1) ../number_data/mode*_train.mat；
%   2) ../number_data/mode*_test_normal.mat；
%   3) ../number_data/mode*_test_fault.mat；
%   4) ../MNSDiPCA/中的训练和在线监测函数。
%
% 输出目录：
%   当前文件夹/results/
%
% 输出文件：
%   mnsdipca_forgetting_results.json（绘图直接读取的结果）；
%   mnsdipca_forgetting_results.mat（模型历史和完整指标缓存）；
%   mnsdipca_forgetting_summary.csv；
%   mnsdipca_forgetting_detail.csv；
%   mnsdipca_final_historical_backtest.csv。

    this_dir = fileparts(mfilename('fullpath'));
    repo_root = fileparts(this_dir);
    data_root = fullfile(repo_root, 'number_data');
    method_dir = fullfile(repo_root, 'MNSDiPCA');
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir, method_dir);

    fprintf('\n========== 新增方法：MNSDiPCA遗忘率评估 ==========\n');
    data = load_number_forgetting_data(data_root);

    params = struct();
    params.lag_order = 1;
    params.latent_variables = 6;
    params.lambda1 = 1;
    params.rho_w = 1e6;
    params.rho_beta = 1e6;
    params.replay = '截至当前阶段的全部历史正常训练样本';

    confidence_level = 0.99;
    seed_list = 42:46;
    n_repeats = numel(seed_list);
    n_modes = data.n_modes;
    model_histories = cell(n_repeats, n_modes);
    fdr = nan(n_repeats, n_modes, n_modes);
    far = nan(n_repeats, n_modes, n_modes);
    accuracy = nan(n_repeats, n_modes, n_modes);
    t_phi_limits = nan(n_repeats, n_modes);
    t_c_limits = nan(n_repeats, n_modes);

    for repeat = 1:n_repeats
        fprintf('\nMNSDiPCA训练与回测：重复 %d/%d，随机种子=%d\n', ...
            repeat, n_repeats, seed_list(repeat));
        rng(seed_list(repeat), 'twister');
        historical_training = [];

        for stage = 1:n_modes
            current_training = data.train{stage}.';
            [model, ~] = Train_MNSDIPCA(current_training, ...
                historical_training, params.lag_order, ...
                params.latent_variables, params.lambda1, ...
                params.rho_w, params.rho_beta);
            pooled_training = [historical_training; current_training];
            stats = Compute_Mode_Stats(model, pooled_training, ...
                confidence_level);

            model_histories{repeat, stage} = model;
            t_phi_limits(repeat, stage) = stats.Thresh_T_phi;
            t_c_limits(repeat, stage) = stats.Thresh_T_c;

            for mode = 1:stage
                normal = data.test_normal{mode}.';
                fault = data.test_fault{mode}.';
                sequence = [normal; fault];
                monitoring = Online_Monitoring(sequence, model, stats);
                alarms = monitoring.T_phi > stats.Thresh_T_phi | ...
                    monitoring.T_c > stats.Thresh_T_c;

                normal_indices = (params.lag_order + 1):size(normal, 1);
                fault_indices = (size(normal, 1) + 1):size(sequence, 1);
                normal_alarms = alarms(normal_indices);
                fault_alarms = alarms(fault_indices);
                far(repeat, stage, mode) = mean(normal_alarms) * 100;
                fdr(repeat, stage, mode) = mean(fault_alarms) * 100;
                accuracy(repeat, stage, mode) = ...
                    (sum(~normal_alarms) + sum(fault_alarms)) / ...
                    (numel(normal_alarms) + numel(fault_alarms)) * 100;
            end

            stage_accuracy = reshape( ...
                accuracy(repeat, stage, 1:stage), 1, []);
            fprintf('  阶段M%d：已学习工况平均准确率=%.3f%%，', ...
                stage, mean(stage_accuracy));
            fprintf('T_phi^2控制限=%.6g，T_c^2控制限=%.6g\n', ...
                stats.Thresh_T_phi, stats.Thresh_T_c);
            historical_training = pooled_training;
        end
    end

    % MNSDiPCA采用两个统计量的“或”报警。汇总表中的ControlLimit记为
    % 归一化联合报警边界1，两个原始控制限完整保存在control_limit_details。
    normalized_combined_limits = ones(n_repeats, n_modes);
    [result, summary_table, detail_table, final_table] = ...
        assemble_forgetting_metrics('MNSDiPCA', fdr, far, accuracy, ...
        normalized_combined_limits, confidence_level, seed_list);
    result.algorithm_parameters = params;
    result.monitoring_statistic = 'T_phi^2 OR T_c^2';
    result.control_limit_details = struct( ...
        'T_phi', t_phi_limits, 'T_c', t_c_limits, ...
        'combined_normalized_boundary', 1);
    result.evaluation_description = [ ...
        '五工况数值仿真数据的MNSDiPCA持续学习遗忘率评估。', ...
        '每个阶段使用截至该阶段的全部正常训练数据重新估计99%控制限，', ...
        '并以T_phi^2或T_c^2任一超限作为报警。'];
    result.valid_sample_policy = ...
        '每段测试序列的前lag_order个正常样本不参与动态监测评价';
    result.model_histories = model_histories;
    result.normalization_mu = data.mu;
    result.normalization_sigma = data.sigma;

    save_forgetting_outputs(output_dir, 'mnsdipca', result, ...
        summary_table, detail_table, final_table);
    fprintf('MNSDiPCA结果已保存到：%s\n', output_dir);
end
