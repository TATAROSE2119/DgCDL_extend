function [X_train, X_test] = load_TE_data(mode_id)
%LOAD_TE_DATA Load TE normal data for training (no train/test split).
%
%   Training data: for each mode, only uses the normal file m*d00.mat
%   and keeps the first 2000 samples.
%
%   Inputs:
%       mode_id : 1, 2, 3, 4  -> TE_data/M1..M4
%   Outputs:
%       X_train : [samples x features], first 2000 normal samples
%       X_test  : empty (test sequences are built in evaluate_faults)

    if nargin < 1
        error('load_TE_data: mode_id (1..4) is required.');
    end

    folder_name = fullfile('TE_data', sprintf('M%d', mode_id));
    if ~isfolder(folder_name)
        error('load_TE_data: data folder does not exist: %s', folder_name);
    end

    base_name = sprintf('m%dd00', mode_id);
    mat_path  = fullfile(folder_name, [base_name '.mat']);
    if ~isfile(mat_path)
        error('load_TE_data: file not found: %s', mat_path);
    end

    long_len = 2000;
    Y = load_tep_data(mat_path, base_name, long_len);  % [features x samples]
    X_train = Y.';    % [samples x features]
    if ~isfloat(X_train)
        X_train = double(X_train);
    end

    X_test = [];      % no test set

    fprintf('Mode %d: Loaded %d training samples from %s (first %d points). No test set.\n', ...
            mode_id, size(X_train, 1), base_name, long_len);
end

