function [dictionary, codes] = ircdl_ksvd(samples, initial_dictionary, ...
    sparsity, n_iterations)
% IRCDL_KSVD 按论文算法1和算法2训练当前工况独立字典。
%
% 输入：
%   samples            - 正常训练数据，变量数 x 样本数；
%   initial_dictionary - 列归一化随机初始字典；
%   sparsity           - OMP稀疏度；
%   n_iterations       - K-SVD迭代次数。
%
% 输出：
%   dictionary、codes - 最终字典及其稀疏编码。

    dictionary = initial_dictionary;
    n_atoms = size(dictionary, 2);
    n_samples = size(samples, 2);
    codes = zeros(n_atoms, n_samples);

    for iteration = 1:n_iterations
        codes = ircdl_omp(dictionary, samples, sparsity);
        for atom = 1:n_atoms
            used = find(abs(codes(atom, :)) > 0);
            if isempty(used)
                residual_energy = sum((samples - dictionary * codes).^2, 1);
                [~, replacement] = max(residual_energy);
                candidate = samples(:, replacement);
                candidate_norm = norm(candidate);
                if candidate_norm > 1e-12
                    dictionary(:, atom) = candidate / candidate_norm;
                end
                continue;
            end

            previous_atom = dictionary(:, atom);
            dictionary(:, atom) = 0;
            residual = samples(:, used) - dictionary * codes(:, used);
            if ~all(isfinite(residual), 'all') || ...
                    norm(residual, 'fro') < 1e-12
                dictionary(:, atom) = previous_atom;
                continue;
            end
            [left_vectors, singular_values, right_vectors] = ...
                svd(residual, 'econ');
            dictionary(:, atom) = left_vectors(:, 1);
            codes(atom, used) = singular_values(1, 1) * ...
                right_vectors(:, 1)';
        end

        norms = vecnorm(dictionary);
        norms(norms < 1e-12 | ~isfinite(norms)) = 1;
        dictionary = dictionary ./ norms;
    end
end
