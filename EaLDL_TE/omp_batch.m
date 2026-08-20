function X = omp_batch(D, Y, T)
%OMP_BATCH Simple OMP sparse coding for a batch of samples.
%   X = OMP_BATCH(D, Y, T) computes sparse codes for all columns of Y
%   under dictionary D with at most T non-zero entries per column.
%
%   D : [m x K] dictionary
%   Y : [m x M] data matrix
%   T : sparsity level
%   X : [K x M] sparse coefficient matrix

    [~, M] = size(Y);
    K = size(D, 2);
    X = zeros(K, M);

    for i = 1:M
        residual = Y(:, i);
        idx_set = [];
        x_temp = [];
        for t = 1:T
            proj = D' * residual;           % [K x 1]
            [~, pos] = max(abs(proj));
            if any(idx_set == pos)
                break;
            end
            idx_set = [idx_set, pos];

            Ds = D(:, idx_set);            % [m x |idx_set|]
            x_temp = Ds \ Y(:, i);         % least-squares
            residual = Y(:, i) - Ds * x_temp;

            if norm(residual) < 1e-6
                break;
            end
        end

        if ~isempty(idx_set)
            X(idx_set, i) = x_temp;
        end
    end
end

