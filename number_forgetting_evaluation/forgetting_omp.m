function X = forgetting_omp(D, Y, sparsity)
% FORGETTING_OMP 遗忘率实验统一使用的正交匹配追踪稀疏编码函数。
%
% 当前文件用途：
%   对一个或多个样本执行OMP，使四种方法的控制限回算和测试评价
%   使用相同的稀疏编码实现。
%
% 输入：
%   D        - 字典，大小为“变量数 x 原子数”；
%   Y        - 样本矩阵，大小为“变量数 x 样本数”；
%   sparsity - 每个样本允许使用的最大非零原子数。
%
% 输出：
%   X - 稀疏编码矩阵，大小为“原子数 x 样本数”。

    if isvector(Y)
        Y = Y(:);
    end

    n_atoms = size(D, 2);
    n_samples = size(Y, 2);
    X = zeros(n_atoms, n_samples);

    for sample = 1:n_samples
        y = Y(:, sample);
        residual = y;
        active = zeros(1, sparsity);
        active_count = 0;
        coefficients = [];

        for step = 1:sparsity
            projection = D' * residual;
            if active_count > 0
                projection(active(1:active_count)) = 0;
            end
            [max_projection, atom] = max(abs(projection));
            if isempty(atom) || max_projection < 1e-12
                break;
            end

            active_count = active_count + 1;
            active(active_count) = atom;
            selected = active(1:active_count);
            selected_dictionary = D(:, selected);
            coefficients = selected_dictionary \ y;
            residual = y - selected_dictionary * coefficients;

            if norm(residual) < 1e-10
                break;
            end
        end

        if active_count > 0
            X(active(1:active_count), sample) = coefficients;
        end
    end
end
