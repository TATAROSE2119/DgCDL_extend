function run_additional_forgetting_number()
% RUN_ADDITIONAL_FORGETTING_NUMBER 只运行新增的两种遗忘率实验并绘图。
%
% 当前脚本用途：
%   保持已有EaLDL、GILDL、DMCDL和DgCDL四个JSON结果文件不变，
%   仅运行MNSDiPCA与SLSSA的5工况数值遗忘率实验；随后读取六个JSON
%   文件，重新生成监测准确率图、遗忘率图和汇总文件。
%
% 输入：
%   1) 当前文件夹/results/中已有的四个*_forgetting_results.json；
%   2) ../number_data/中的5工况训练、正常测试和故障测试数据；
%   3) ../MNSDiPCA/与../SLSSA/中的算法函数。
%
% 输出目录：
%   当前文件夹/results/
%
% 新增输出：
%   mnsdipca_forgetting_results.json及其MAT/CSV结果；
%   slssa_forgetting_results.json及其MAT/CSV结果。
%
% 更新输出：
%   number_monitoring_accuracy_comparison.png/.fig；
%   number_forgetting_rate_comparison.png/.fig；
%   number_forgetting_stage_comparison.csv；
%   number_forgetting_final_comparison.csv；
%   number_forgetting_comparison.mat。

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);

    existing_prefixes = {'ealdl', 'gildl', 'dmcdl', 'dgcdl'};
    for index = 1:numel(existing_prefixes)
        json_path = fullfile(output_dir, sprintf( ...
            '%s_forgetting_results.json', existing_prefixes{index}));
        if ~isfile(json_path)
            error('run_additional_forgetting_number:MissingExistingJSON', ...
                '缺少已有方法的JSON文件：%s', json_path);
        end
    end

    fprintf('============================================================\n');
    fprintf('只新增MNSDiPCA与SLSSA遗忘率结果，不改写已有四个JSON\n');
    fprintf('执行顺序：MNSDiPCA -> SLSSA -> 六种方法汇总绘图\n');
    fprintf('============================================================\n');

    total_timer = tic;
    run_mnsdipca_forgetting_number();
    run_slssa_forgetting_number();
    step5_plot_forgetting_comparison_number();

    fprintf('\n新增实验和绘图完成，总耗时 %.2f 分钟。\n', ...
        toc(total_timer) / 60);
    fprintf('结果目录：%s\n', output_dir);
end
