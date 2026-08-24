function data = generate_ircdl_paper_number_data(random_seed, output_dir)
% GENERATE_IRCDL_PAPER_NUMBER_DATA 生成IRCDL论文表I的四工况数据。
%
% 当前脚本用途：
%   按论文式(33)、表I和数值实验说明生成4个依次到达的工况。每个
%   工况含1000个正常训练样本、500个正常测试样本和500个故障测试
%   样本；故障通过在y3上加入[+3,-3,+3,-3]偏置产生。
%
% 输入：
%   random_seed - 数据生成随机种子；默认42。
%   output_dir  - 可选保存目录；为空时只返回内存数据，不写文件。
%
% 输出：
%   data.train/test_normal/test_fault均为“变量数 x 样本数”元胞数组。
%   若指定output_dir，同时输出mode*_train.mat、mode*_test_normal.mat、
%   mode*_test_fault.mat和ircdl_paper_number_data_metadata.json。
%
% 数据来源说明：
%   表I中的N(mu,sigma)按“均值、标准差”实现，即s2标准差为0.1，
%   噪声标准差为0.01；U(a,b)按区间[a,b]上的均匀分布实现。

    if nargin < 1 || isempty(random_seed)
        random_seed = 42;
    end
    if nargin < 2
        output_dir = '';
    end
    validateattributes(random_seed, {'numeric'}, ...
        {'scalar', 'integer', 'nonnegative', 'finite'});
    rng(random_seed, 'twister');

    mixing = [ ...
         0.55,  0.82, 0.94; ...
         0.23,  0.45, 0.62; ...
        -0.61,  0.62, 0.41; ...
         0.49,  0.79, 0.89; ...
         0.89, -0.92, 0.06; ...
         0.76,  0.74, 0.35; ...
         0.46,  0.28, 0.81; ...
        -0.02,  0.41, 0.01];
    s1_bounds = [10, 10.3; 20, 20.3; 0, 0.3; 30, 30.5];
    s2_mean = [1, 1, 2, 5];
    s2_standard_deviation = 0.1 * ones(1, 4);
    s3_bounds = [0, 1; 10, 11; 20, 21; -20, -19.5];
    noise_mean = [0, 0, 0, 2];
    noise_standard_deviation = 0.01 * ones(1, 4);
    fault_bias_y3 = [3, -3, 3, -3];

    n_modes = 4;
    n_train = 1000;
    n_test_normal = 500;
    n_test_fault = 500;
    data = struct();
    data.n_modes = n_modes;
    data.train = cell(n_modes, 1);
    data.test_normal = cell(n_modes, 1);
    data.test_fault = cell(n_modes, 1);

    for mode = 1:n_modes
        train_rows = draw_normal_process_samples(n_train, mode, mixing, ...
            s1_bounds, s2_mean, s2_standard_deviation, s3_bounds, ...
            noise_mean, noise_standard_deviation);
        test_rows = draw_normal_process_samples( ...
            n_test_normal + n_test_fault, mode, mixing, s1_bounds, ...
            s2_mean, s2_standard_deviation, s3_bounds, noise_mean, ...
            noise_standard_deviation);
        normal_rows = test_rows(1:n_test_normal, :);
        fault_rows = test_rows(n_test_normal + 1:end, :);
        fault_rows(:, 3) = fault_rows(:, 3) + fault_bias_y3(mode);

        data.train{mode} = train_rows';
        data.test_normal{mode} = normal_rows';
        data.test_fault{mode} = fault_rows';

        if ~isempty(output_dir)
            if ~isfolder(output_dir)
                mkdir(output_dir);
            end
            train_data = train_rows;
            test_normal_data = normal_rows;
            test_fault_data = fault_rows;
            save(fullfile(output_dir, sprintf('mode%d_train.mat', mode)), ...
                'train_data');
            save(fullfile(output_dir, ...
                sprintf('mode%d_test_normal.mat', mode)), ...
                'test_normal_data');
            save(fullfile(output_dir, ...
                sprintf('mode%d_test_fault.mat', mode)), ...
                'test_fault_data');
        end
    end

    data.parameters = struct( ...
        'mixing_matrix', mixing, ...
        's1_uniform_bounds', s1_bounds, ...
        's2_normal_mean', s2_mean, ...
        's2_normal_standard_deviation', s2_standard_deviation, ...
        's3_uniform_bounds', s3_bounds, ...
        'noise_normal_mean', noise_mean, ...
        'noise_normal_standard_deviation', ...
        noise_standard_deviation, ...
        'fault_bias_y3', fault_bias_y3);
    data.random_seed = random_seed;

    if ~isempty(output_dir)
        metadata = struct();
        metadata.source = 'IRCDL paper equation (33) and Table I';
        metadata.random_seed = random_seed;
        metadata.n_train_per_mode = n_train;
        metadata.n_normal_test_per_mode = n_test_normal;
        metadata.n_fault_test_per_mode = n_test_fault;
        metadata.orientation_in_mat_files = 'samples x variables';
        metadata.normal_parameterization = ...
            'N(mu,sigma): the second parameter is standard deviation';
        metadata.uniform_parameterization = ...
            'U(a,b): lower and upper interval bounds';
        metadata.parameters = data.parameters;
        write_json(fullfile(output_dir, ...
            'ircdl_paper_number_data_metadata.json'), metadata);
    end
end

function samples = draw_normal_process_samples(n_samples, mode, mixing, ...
    s1_bounds, s2_mean, s2_standard_deviation, s3_bounds, ...
    noise_mean, noise_standard_deviation)
    s1 = s1_bounds(mode, 1) + diff(s1_bounds(mode, :)) * ...
        rand(n_samples, 1);
    s2 = s2_mean(mode) + s2_standard_deviation(mode) * ...
        randn(n_samples, 1);
    s3 = s3_bounds(mode, 1) + diff(s3_bounds(mode, :)) * ...
        rand(n_samples, 1);
    latent = [s1, s2, s3];
    noise = noise_mean(mode) + noise_standard_deviation(mode) * ...
        randn(n_samples, size(mixing, 1));
    samples = latent * mixing' + noise;
end

function write_json(path, value)
    encoded = jsonencode(value, 'PrettyPrint', true);
    file_id = fopen(path, 'w', 'n', 'UTF-8');
    if file_id < 0
        error('generate_ircdl_paper_number_data:CannotWriteJson', ...
            '无法写入JSON文件：%s', path);
    end
    cleanup = onCleanup(@() fclose(file_id));
    fwrite(file_id, encoded, 'char');
end
