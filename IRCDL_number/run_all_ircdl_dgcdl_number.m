% RUN_ALL_IRCDL_DGCDL_NUMBER IRCDL在DgCDL数值数据上的一键实验入口。
%
% 当前脚本用途：
%   先运行IRCDL五工况建模和监测，将全部结果保存为JSON/MAT/CSV；
%   再从JSON生成与DgCDL_number监测图同风格的FIG和600 dpi PNG。
%
% 输入：
%   ../number_data/中的5个工况训练、正常测试和故障测试MAT文件；
%   ../IRCDL/中的IRCDL公式级算法函数。
%
% 输出：
%   ./results/ircdl_number_monitoring_results.json/.mat；
%   ./results/ircdl_number_FDR_FAR_summary.csv；
%   ./results/ircdl_number_mode_summary.csv；
%   ./results/ircdl_number_monitoring.fig/.png。
%
% 手动运行：
%   run('IRCDL_number/run_all_ircdl_dgcdl_number.m')

clear;
clc;

this_dir = fileparts(mfilename('fullpath'));
addpath(this_dir, fullfile(fileparts(this_dir), 'IRCDL'));

run_ircdl_dgcdl_number_experiment();
plot_ircdl_dgcdl_number_from_json();

fprintf('\nIRCDL在DgCDL数值数据上的实验全部完成。\n');
