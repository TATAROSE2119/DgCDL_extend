function run_all_forgetting_number()
% RUN_ALL_FORGETTING_NUMBER 按既定顺序运行四种方法的遗忘率实验。
%
% 当前脚本用途：
%   依次执行EaLDL、GILDL、DMCDL和DgCDL的5工况数值遗忘率评估，
%   最后自动生成四种方法的对比图、汇总CSV和完整MAT结果。
%
% 输入：
%   ../number_data/中的5工况训练/正常测试/故障测试数据，以及各方法
%   在原项目目录中的基础算法函数。
%
% 输出目录：
%   当前文件夹/results/
%
% 主要输出：
%   四种方法各自的*_forgetting_results.json及CSV文件；
%   同时保留*_forgetting_results.mat作为绘图和复现实验的内部缓存；
%   number_forgetting_rate_comparison.png/.fig；
%   number_forgetting_stage_comparison.csv；
%   number_forgetting_final_comparison.csv。

    this_dir = fileparts(mfilename('fullpath'));
    addpath(this_dir);
    if ~isfolder(fullfile(this_dir, 'results'))
        mkdir(fullfile(this_dir, 'results'));
    end

    fprintf('============================================================\n');
    fprintf('5工况数值数据：四种方法遗忘率顺序评估\n');
    fprintf('执行顺序：EaLDL -> GILDL -> DMCDL -> DgCDL -> 汇总绘图\n');
    fprintf('============================================================\n');

    total_timer = tic;
    step1_ealdl_forgetting_number();
    step2_gildl_forgetting_number();
    step3_dmcdl_forgetting_number();
    step4_dgcdl_forgetting_number();
    step5_plot_forgetting_comparison_number();

    fprintf('\n全部遗忘率实验完成，总耗时 %.2f 分钟。\n', ...
        toc(total_timer) / 60);
    fprintf('结果目录：%s\n', fullfile(this_dir, 'results'));
end
