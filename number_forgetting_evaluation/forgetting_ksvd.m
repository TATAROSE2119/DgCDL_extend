function [D, X] = forgetting_ksvd(Y, D_init, sparsity, n_iter)
% FORGETTING_KSVD 四种方法初始建模时共用的简化K-SVD实现。
%
% 当前文件用途：
%   按照现有数值仿真脚本的K-SVD逻辑完成稀疏编码和逐原子SVD更新，
%   用于GILDL与DgCDL的初始/当前工况独立字典训练。
%
% 输入：
%   Y        - 正常训练数据，大小为“变量数 x 样本数”；
%   D_init   - 列归一化后的初始字典；
%   sparsity - OMP稀疏度；
%   n_iter   - K-SVD迭代次数。
%
% 输出：
%   D - 更新后的字典；
%   X - 最后一轮稀疏编码矩阵。

    D = D_init;
    n_atoms = size(D, 2);
    n_samples = size(Y, 2);
    X = zeros(n_atoms, n_samples);

    for iteration = 1:n_iter
        X = forgetting_omp(D, Y, sparsity);

        for atom = 1:n_atoms
            used = find(abs(X(atom, :)) > 0);
            if isempty(used)
                continue;
            end

            old_atom = D(:, atom);
            D(:, atom) = 0;
            residual = Y(:, used) - D * X(:, used);
            if ~any(isfinite(residual(:))) || norm(residual, 'fro') < 1e-12
                D(:, atom) = old_atom;
                continue;
            end

            [U, S, V] = svd(residual, 'econ');
            D(:, atom) = U(:, 1);
            X(atom, used) = S(1, 1) * V(:, 1)';
        end

        norms = vecnorm(D);
        norms(norms < 1e-12) = 1;
        D = D ./ norms;
    end
end
