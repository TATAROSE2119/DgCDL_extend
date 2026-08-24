function [T_target, T_lagged] = Construct_Lagged_Matrix(T, s)
%CONSTRUCT_LAGGED_MATRIX Build lagged matrix for VAR(s) model.
%
%   [T_target, T_lagged] = Construct_Lagged_Matrix(T, s)

    [N, l] = size(T);
    if N <= s
        error('Construct_Lagged_Matrix: N=%d must be greater than s=%d.', N, s);
    end

    T_target = T(s+1:N, :);
    T_lagged = zeros(N - s, l * s);

    for k = s+1:N
        row = [];
        for j = 1:s
            row = [row, T(k - j, :)]; %#ok<AGROW>
        end
        T_lagged(k - s, :) = row;
    end
end

