function run_all_number_parameter_sensitivity()
% RUN_ALL_NUMBER_PARAMETER_SENSITIVITY 数值仿真参数敏感性完整运行入口。
%
% 当前脚本用途：
%   按顺序完成DgCDL参数敏感性训练、JSON结果导出以及论文图生成。
%   训练阶段先生成可读、可直接修改的JSON；绘图阶段随后仅从该JSON
%   读取数据，不依赖训练工作区或MAT结果文件。
%
% 输入：
%   无函数输入。数值仿真训练/测试数据从以下目录加载：
%   ../number_data/
%
% 输出目录：
%   当前文件夹/results/
%
% 输出文件：
%   number_parameter_sensitivity_results.json
%   number_parameter_sensitivity_fdr_far_lambda.fig/.png
%   number_parameter_sensitivity_fdr_far_K.fig/.png
%   number_parameter_sensitivity_fdr_far_s.fig/.png
%   number_parameter_sensitivity_fdr_far_rho.fig/.png
%   number_parameter_sensitivity_fdr_far_eta.fig/.png
%
% PNG输出分辨率：
%   600 dpi。

    this_dir = fileparts(mfilename('fullpath'));
    addpath(this_dir);

    json_path = run_number_parameter_sensitivity('full');
    plot_number_parameter_sensitivity_from_json(json_path);

    fprintf('\n参数敏感性训练和绘图均已完成。\n');
    fprintf('全部输出位于：%s\n', fullfile(this_dir, 'results'));
end
