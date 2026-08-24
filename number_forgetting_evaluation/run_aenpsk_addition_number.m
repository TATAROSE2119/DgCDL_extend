function run_aenpsk_addition_number()
% RUN_AENPSK_ADDITION_NUMBER 只新增AE-NPSK并更新七方法遗忘率图。
%
% 当前脚本用途：
%   保持已有EaLDL、GILDL、DMCDL、DgCDL、MNSDiPCA和SLSSA六个
%   JSON文件不变；运行AE-NPSK (Joint)五阶段实验，生成其独立JSON，
%   再重新生成七方法比较图和汇总文件。
%
% 输入：
%   ./results/中已有六个*_forgetting_results.json；
%   ../number_data/数值数据及../AE-NPSK/算法函数。
%
% 输出：
%   ./results/aenpsk_forgetting_results.json/.mat及CSV；
%   更新number_forgetting_plot_data.json、两张FIG/PNG和汇总CSV/MAT。

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);
    existing_prefixes = {'ealdl', 'gildl', 'dmcdl', 'dgcdl', ...
        'mnsdipca', 'slssa'};
    for index = 1:numel(existing_prefixes)
        json_path = fullfile(output_dir, sprintf( ...
            '%s_forgetting_results.json', existing_prefixes{index}));
        if ~isfile(json_path)
            error('run_aenpsk_addition_number:MissingExistingJSON', ...
                '缺少已有方法JSON：%s', json_path);
        end
    end

    fprintf('============================================================\n');
    fprintf('只新增AE-NPSK (Joint)，不改写已有六个方法JSON\n');
    fprintf('执行顺序：AE-NPSK五阶段五次重复 -> 七方法汇总绘图\n');
    fprintf('============================================================\n');
    total_timer = tic;
    run_aenpsk_forgetting_number();
    step5_plot_forgetting_comparison_number();
    fprintf('\nAE-NPSK新增实验与绘图完成，总耗时%.2f分钟。\n', ...
        toc(total_timer) / 60);
end
