function data = load_aenpsk_number_data(data_root, options)
% LOAD_AENPSK_NUMBER_DATA 加载DgCDL_number同一五工况数值数据。
%
% 输入：
%   ../number_data/mode1...mode5的train、test_normal、test_fault MAT文件。
%
% 处理：
%   默认使用全部正常训练数据的联合均值与标准差进行标准化，符合
%   AE-NPSK离线多工况联合建模流程；可通过normalization_mode设置为
%   per_mode_dgcdl，复核DgCDL逐工况标准化。随后按联合训练集幅值缩放
%   至[-0.95,0.95]，以匹配论文的tanh解码器有效输出范围。
%
% 输出：
%   data结构体，所有样本排列均为“变量数 x 样本数”。

    if nargin < 1 || ~isfolder(data_root)
        error('load_aenpsk_number_data:DataRootNotFound', ...
            'number_data目录不存在：%s', string(data_root));
    end
    if nargin < 2 || isempty(options)
        options = aenpsk_default_options();
    end

    n_modes = 5;
    train_raw = cell(n_modes, 1);
    normal_raw = cell(n_modes, 1);
    fault_raw = cell(n_modes, 1);
    mu = cell(n_modes, 1);
    sigma = cell(n_modes, 1);

    for mode = 1:n_modes
        train_raw{mode} = load_first_matrix(fullfile(data_root, ...
            sprintf('mode%d_train.mat', mode)));
        normal_raw{mode} = load_first_matrix(fullfile(data_root, ...
            sprintf('mode%d_test_normal.mat', mode)));
        fault_raw{mode} = load_first_matrix(fullfile(data_root, ...
            sprintf('mode%d_test_fault.mat', mode)));

        train_raw{mode} = orient_features_by_samples(train_raw{mode});
        normal_raw{mode} = orient_features_by_samples(normal_raw{mode});
        fault_raw{mode} = orient_features_by_samples(fault_raw{mode});
    end

    train_standardized = cell(n_modes, 1);
    normal_standardized = cell(n_modes, 1);
    fault_standardized = cell(n_modes, 1);
    switch lower(string(options.normalization_mode))
        case "pooled"
            pooled_train = [train_raw{:}];
            pooled_mu = mean(pooled_train, 2);
            pooled_sigma = std(pooled_train, 0, 2);
            pooled_sigma(pooled_sigma < 1e-8) = 1;
            for mode = 1:n_modes
                mu{mode} = pooled_mu;
                sigma{mode} = pooled_sigma;
                train_standardized{mode} = ...
                    (train_raw{mode} - pooled_mu) ./ pooled_sigma;
                normal_standardized{mode} = ...
                    (normal_raw{mode} - pooled_mu) ./ pooled_sigma;
                fault_standardized{mode} = ...
                    (fault_raw{mode} - pooled_mu) ./ pooled_sigma;
            end
        case "per_mode_dgcdl"
            for mode = 1:n_modes
                mu{mode} = mean(train_raw{mode}, 2);
                sigma{mode} = std(train_raw{mode}, 0, 2);
                sigma{mode}(sigma{mode} < 1e-8) = 1;
                train_standardized{mode} = ...
                    (train_raw{mode} - mu{mode}) ./ sigma{mode};
                normal_standardized{mode} = ...
                    (normal_raw{mode} - mu{mode}) ./ sigma{mode};
                fault_standardized{mode} = ...
                    (fault_raw{mode} - mu{mode}) ./ sigma{mode};
            end
        otherwise
            error('load_aenpsk_number_data:UnknownNormalization', ...
                '未知归一化方式：%s', options.normalization_mode);
    end

    all_train_standardized = [train_standardized{:}];
    input_scale = max(max(abs(all_train_standardized), [], 2) / 0.95, 1);

    train = cellfun(@(X) X ./ input_scale, train_standardized, ...
        'UniformOutput', false);
    test_normal = cellfun(@(X) X ./ input_scale, normal_standardized, ...
        'UniformOutput', false);
    test_fault = cellfun(@(X) X ./ input_scale, fault_standardized, ...
        'UniformOutput', false);

    train_all = [train{:}];
    test_all = [];
    labels = [];
    mode_boundaries = zeros(1, n_modes);
    fault_ranges = zeros(n_modes, 2);
    for mode = 1:n_modes
        mode_start = size(test_all, 2) + 1;
        mode_normal = test_normal{mode};
        mode_fault = test_fault{mode};
        test_all = [test_all, mode_normal, mode_fault]; %#ok<AGROW>
        labels = [labels, zeros(1, size(mode_normal, 2)), ...
            ones(1, size(mode_fault, 2))]; %#ok<AGROW>
        fault_ranges(mode, :) = [mode_start + size(mode_normal, 2), ...
            size(test_all, 2)];
        mode_boundaries(mode) = size(test_all, 2);
    end

    data = struct();
    data.n_modes = n_modes;
    data.train = train;
    data.test_normal = test_normal;
    data.test_fault = test_fault;
    data.train_all = train_all;
    data.test_all = test_all;
    data.labels = labels;
    data.mode_boundaries = mode_boundaries;
    data.fault_ranges = fault_ranges;
    data.mu = mu;
    data.sigma = sigma;
    data.input_scale = input_scale;
    data.normalization_mode = char(options.normalization_mode);
    data.data_root = data_root;
end

function X = load_first_matrix(mat_path)
    if ~isfile(mat_path)
        error('load_aenpsk_number_data:MissingFile', ...
            '找不到数据文件：%s', mat_path);
    end
    loaded = load(mat_path);
    names = fieldnames(loaded);
    X = [];
    for i = 1:numel(names)
        candidate = loaded.(names{i});
        if isnumeric(candidate) && ismatrix(candidate) && ~isempty(candidate)
            X = double(candidate);
            break;
        end
    end
    if isempty(X)
        error('load_aenpsk_number_data:NoNumericMatrix', ...
            '数据文件中没有二维数值矩阵：%s', mat_path);
    end
end

function X = orient_features_by_samples(X)
    if size(X, 1) > size(X, 2)
        X = X.';
    end
end
