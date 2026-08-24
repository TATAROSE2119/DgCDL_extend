% RUN_ALL_IRCDL_NUMBER_REPRODUCTION IRCDL论文数值实验一键入口。
%
% 当前脚本用途：
%   依次完成论文四工况数据生成、IRCDL五次独立重复实验、JSON/CSV
%   汇总，并从JSON生成可编辑FIG和600 dpi PNG。
%
% 输入：
%   无需手工准备数据；数据由generate_ircdl_paper_number_data.m生成，
%   IRCDL核心算法从../IRCDL/加载。
%
% 输出目录：
%   ./paper_number_data/保存随机种子42的可复核数据；
%   ./results/保存JSON、MAT、CSV、FIG和PNG结果。
%
% 手动运行方式：
%   在MATLAB中将当前文件夹切换到项目根目录后运行：
%   run('IRCDL_number/run_all_ircdl_number_reproduction.m')

clear;
clc;

this_file = mfilename('fullpath');
this_dir = fileparts(this_file);
addpath(this_dir, fullfile(fileparts(this_dir), 'IRCDL'));

run_ircdl_number_reproduction();
plot_ircdl_number_reproduction_from_json();

fprintf('\n全部完成。请查看：%s\n', fullfile(this_dir, 'results'));
