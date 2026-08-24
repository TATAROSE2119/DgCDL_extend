function X = load_cuihua_data(mat_path, var_name)
%LOAD_CUIHUA_DATA Load Cuihua dataset .mat file as numeric matrix.
%   X = load_cuihua_data(mat_path, var_name)
%   The variable can be a numeric matrix or a cell array of scalars.

    S = load(mat_path, var_name);
    if ~isfield(S, var_name)
        error('load_cuihua_data: variable %s not found in %s', var_name, mat_path);
    end

    data = S.(var_name);
    if iscell(data)
        X = cell2mat(data);
    else
        X = data;
    end

    if ~isfloat(X)
        X = double(X);
    end
end

