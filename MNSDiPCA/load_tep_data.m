function Y = load_tep_data(mat_path, var_name, long_len)
    % Load TE .mat file and apply:
    % - variable selection (delete columns 46, 50, 53:end)
    % - truncate to first long_len samples
    % - standardize is handled in training/online using training mean/std
    % - output as [features x samples]

    data_struct = load(mat_path, var_name);
    X = data_struct.(var_name);  % [time x variables]

    if nargin < 3 || isempty(long_len)
        long_len = size(X, 1);
    end
    long_len = min(long_len, size(X, 1));

    % Column deletion matching Python:
    % Python (0-based): delete 45, 49 and 52: end
    % MATLAB (1-based): delete 46, 50 and 53: end
    cols_to_delete = [46 50 53:size(X, 2)];
    cols_to_delete = cols_to_delete(cols_to_delete <= size(X, 2));
    if ~isempty(cols_to_delete)
        X(:, cols_to_delete) = [];
    end

    % Truncate in time
    X = X(1:long_len, :);

    % Transpose to [features x samples]
    Y = X.';
end
