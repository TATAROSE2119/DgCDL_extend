function data = load_number_forgetting_data(data_root)
% LOAD_NUMBER_FORGETTING_DATA 统一加载遗忘率实验所需的5工况数值数据。
%
% 当前文件用途：
%   读取每个工况的正常训练集、正常测试集和故障测试集，并使用该
%   工况正常训练集的均值与标准差完成标准化，保证四种方法使用完全
%   相同的数据预处理方式。
%
% 输入：
%   data_root - number_data文件夹的绝对路径。
%
% 输入文件：
%   mode1_train.mat ... mode5_train.mat
%   mode1_test_normal.mat ... mode5_test_normal.mat
%   mode1_test_fault.mat  ... mode5_test_fault.mat
%
% 输出：
%   data.train、data.test_normal、data.test_fault：均为5x1元胞数组，
%   每个矩阵的排列为“变量数 x 样本数”；data.mu和data.sigma保存
%   每个工况的训练归一化参数。

    if nargin < 1 || isempty(data_root) || ~isfolder(data_root)
        error('load_number_forgetting_data:DataRootNotFound', ...
            'number_data文件夹不存在：%s', string(data_root));
    end

    n_modes = 5;
    data = struct();
    data.n_modes = n_modes;
    data.train = cell(n_modes, 1);
    data.test_normal = cell(n_modes, 1);
    data.test_fault = cell(n_modes, 1);
    data.mu = cell(n_modes, 1);
    data.sigma = cell(n_modes, 1);
    data.data_root = data_root;

    for mode = 1:n_modes
        train_path = fullfile(data_root, sprintf('mode%d_train.mat', mode));
        normal_path = fullfile(data_root, ...
            sprintf('mode%d_test_normal.mat', mode));
        fault_path = fullfile(data_root, ...
            sprintf('mode%d_test_fault.mat', mode));

        X_train = load_first_numeric_matrix(train_path);
        X_normal = load_first_numeric_matrix(normal_path);
        X_fault = load_first_numeric_matrix(fault_path);

        X_train = orient_as_features_by_samples(X_train);
        X_normal = orient_as_features_by_samples(X_normal);
        X_fault = orient_as_features_by_samples(X_fault);

        mu = mean(X_train, 2);
        sigma = std(X_train, 0, 2);
        sigma(sigma < 1e-8) = 1;

        data.train{mode} = (X_train - mu) ./ sigma;
        data.test_normal{mode} = (X_normal - mu) ./ sigma;
        data.test_fault{mode} = (X_fault - mu) ./ sigma;
        data.mu{mode} = mu;
        data.sigma{mode} = sigma;
    end
end

function X = load_first_numeric_matrix(mat_path)
    if ~isfile(mat_path)
        error('load_number_forgetting_data:FileNotFound', ...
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
        error('load_number_forgetting_data:NoNumericMatrix', ...
            '数据文件中没有可用的数值矩阵：%s', mat_path);
    end
end

function X = orient_as_features_by_samples(X)
    if size(X, 1) > size(X, 2)
        X = X.';
    end
end
