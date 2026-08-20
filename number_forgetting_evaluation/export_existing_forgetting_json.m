function export_existing_forgetting_json()
% EXPORT_EXISTING_FORGETTING_JSON 将已有四种方法MAT结果转换为可读JSON。
%
% 当前脚本用途：
%   无需重新训练模型，直接读取results文件夹中EaLDL、GILDL、DMCDL、
%   DgCDL已有的MAT和CSV结果，并调用统一保存函数生成格式化JSON。
%
% 输入目录：
%   当前文件夹/results/
%
% 输入文件：
%   ealdl/gildl/dmcdl/dgcdl_forgetting_results.mat，以及每种方法对应的
%   forgetting_summary.csv、forgetting_detail.csv和
%   final_historical_backtest.csv。
%
% 输出目录与文件：
%   当前文件夹/results/
%   ealdl_forgetting_results.json
%   gildl_forgetting_results.json
%   dmcdl_forgetting_results.json
%   dgcdl_forgetting_results.json

    this_dir = fileparts(mfilename('fullpath'));
    output_dir = fullfile(this_dir, 'results');
    addpath(this_dir);

    prefixes = {'ealdl', 'gildl', 'dmcdl', 'dgcdl'};
    fprintf('\n========== 导出四种方法的JSON结果 ==========\n');

    for index = 1:numel(prefixes)
        prefix = prefixes{index};
        mat_path = fullfile(output_dir, ...
            sprintf('%s_forgetting_results.mat', prefix));
        summary_path = fullfile(output_dir, ...
            sprintf('%s_forgetting_summary.csv', prefix));
        detail_path = fullfile(output_dir, ...
            sprintf('%s_forgetting_detail.csv', prefix));
        final_path = fullfile(output_dir, ...
            sprintf('%s_final_historical_backtest.csv', prefix));

        required_files = {mat_path, summary_path, detail_path, final_path};
        for file_index = 1:numel(required_files)
            if ~isfile(required_files{file_index})
                error('export_existing_forgetting_json:MissingInput', ...
                    '缺少输入文件：%s', required_files{file_index});
            end
        end

        loaded = load(mat_path, 'result');
        summary_table = readtable(summary_path);
        detail_table = readtable(detail_path);
        final_table = readtable(final_path);
        save_forgetting_outputs(output_dir, prefix, loaded.result, ...
            summary_table, detail_table, final_table);

        fprintf('  已生成：%s_forgetting_results.json\n', prefix);
    end

    fprintf('JSON结果输出目录：%s\n', output_dir);
end
