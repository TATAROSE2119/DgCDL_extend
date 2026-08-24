function codes = ircdl_omp(dictionary, samples, sparsity)
% IRCDL_OMP 使用正交匹配追踪求解IRCDL稀疏编码。
%
% 输入矩阵均采用“变量数 x 样本数”排列。由于自适应权重S会改变
% 构造字典各列的范数，原子选择使用单位范数相关性；最小二乘更新仍
% 使用原始字典列。这样与标准OMP的单位范数字典假设等价。

    if isvector(samples)
        samples = samples(:);
    end
    if size(dictionary, 1) ~= size(samples, 1)
        error('ircdl_omp:DimensionMismatch', ...
            '字典与样本的变量维数不一致。');
    end

    n_atoms = size(dictionary, 2);
    n_samples = size(samples, 2);
    sparsity = min(sparsity, n_atoms);
    codes = zeros(n_atoms, n_samples);

    for sample = 1:n_samples
        y = samples(:, sample);
        residual = y;
        active = zeros(1, sparsity);
        active_count = 0;
        coefficients = [];

        atom_norms = vecnorm(dictionary);
        usable = atom_norms > 1e-12 & isfinite(atom_norms);
        if ~any(usable)
            continue;
        end

        for step = 1:sparsity
            projection = (dictionary' * residual) ./ atom_norms';
            projection(~usable) = 0;
            if active_count > 0
                projection(active(1:active_count)) = 0;
            end
            [maximum_projection, atom] = max(abs(projection));
            if isempty(atom) || maximum_projection < 1e-12
                break;
            end

            active_count = active_count + 1;
            active(active_count) = atom;
            selected = active(1:active_count);
            selected_dictionary = dictionary(:, selected);
            coefficients = lsqminnorm(selected_dictionary, y);
            residual = y - selected_dictionary * coefficients;
            if norm(residual) < 1e-10
                break;
            end
        end

        if active_count > 0
            codes(active(1:active_count), sample) = coefficients;
        end
    end
end
