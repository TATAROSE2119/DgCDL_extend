function experiment = run_all_aenpsk_dgcdl_number(user_options)
% RUN_ALL_AENPSK_DGCDL_NUMBER 一键运行AE-NPSK数值实验并绘图。
%
% 输入：
%   user_options（可选）- AE-NPSK训练参数结构体；不传入时使用论文明确
%   参数及aenpsk_default_options.m记录的实现性默认参数。
%
% 数据输入位置：
%   ../number_data/mode1...mode5的训练、正常测试和故障测试MAT文件。
%
% 输出位置与名称：
%   ./results/aenpsk_number_results.json/.mat；
%   ./results/aenpsk_number_restart_metrics.csv；
%   ./results/aenpsk_number_per_mode_metrics.csv；
%   ./results/aenpsk_number_monitoring.fig/.png。

    if nargin < 1
        user_options = struct();
    end
    this_dir = fileparts(mfilename('fullpath'));
    addpath(this_dir);
    experiment = run_aenpsk_dgcdl_number_experiment(user_options);
    plot_aenpsk_dgcdl_number_from_json();
end
