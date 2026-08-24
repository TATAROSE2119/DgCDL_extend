function [residuals, codes, weights] = ...
    ircdl_adaptive_reconstruct(component_model, samples, options)
% IRCDL_ADAPTIVE_RECONSTRUCT 自适应权重选择和样本重构。
%
% 当前文件用途：
%   根据论文式(12)--(17)，对每个样本交替执行两步：固定对角权重
%   使用OMP求稀疏编码；固定稀疏编码，先求解矩阵方程
%   A*A'*S*U'*U=C，再按论文式(16)--(17)逐行线性拟合对角元素。
%   论文未指定迭代次数和停止阈值，均由options显式给出。
%
% 输入：
%   component_model.U、V、initial_weights - 某一模式前缀低秩模型；
%   samples - 变量数 x 样本数；
%   options - ircdl_default_options输出。
%
% 输出：
%   residuals - 每个样本的平方重构误差；
%   codes     - 最终稀疏编码；
%   weights   - 每个样本对应的自适应对角权重向量。

    U = component_model.U;
    V = component_model.V;
    initial_weights = component_model.initial_weights(:);
    if size(U, 2) ~= size(V, 1) || ...
            numel(initial_weights) ~= size(U, 2)
        error('ircdl_adaptive_reconstruct:InvalidComponentModel', ...
            'U、V和initial_weights的低秩维数不一致。');
    end
    if size(samples, 1) ~= size(U, 1)
        error('ircdl_adaptive_reconstruct:DimensionMismatch', ...
            '样本变量数与低秩模型不一致。');
    end

    n_samples = size(samples, 2);
    n_atoms = size(V, 2);
    rank_count = size(U, 2);
    residuals = zeros(1, n_samples);
    codes = zeros(n_atoms, n_samples);
    weights = zeros(rank_count, n_samples);
    initial_scale = max(1, max(abs(initial_weights)));
    absolute_cap = options.weight_cap * initial_scale;

    for sample = 1:n_samples
        y = samples(:, sample);
        current_weights = initial_weights;

        for iteration = 1:options.weight_max_iterations
            dictionary = U * diag(current_weights) * V;
            current_code = ircdl_omp(dictionary, y, options.sparsity);
            updated_weights = solve_paper_linear_weights( ...
                U, V, current_code, y, options.weight_ridge);
            if any(~isfinite(updated_weights))
                updated_weights = current_weights;
            end
            if options.nonnegative_weights
                updated_weights = max(updated_weights, 0);
            end
            updated_weights = min(max(updated_weights, ...
                -absolute_cap), absolute_cap);

            relative_change = norm(updated_weights - current_weights) / ...
                max(norm(current_weights), 1);
            current_weights = updated_weights;
            if relative_change <= options.weight_tolerance
                break;
            end
        end

        dictionary = U * diag(current_weights) * V;
        current_code = ircdl_omp(dictionary, y, options.sparsity);
        residual = y - dictionary * current_code;
        residuals(sample) = real(residual' * residual);
        codes(:, sample) = current_code;
        weights(:, sample) = current_weights;
    end

    residuals(~isfinite(residuals)) = realmax('double');
    residuals = max(residuals, 0);
end

function diagonal_weights = solve_paper_linear_weights(U, V, code, y, ridge)
% 复现论文式(14)--(17)的两次正交分解和逐行线性拟合。
    A = V * code;
    left_matrix = A * A';
    right_matrix = U' * U;
    C = A * y' * U;

    [left_vectors, left_values] = eig( ...
        (left_matrix + left_matrix') / 2);
    inverse_left = stable_diagonal_inverse(diag(left_values), ridge);
    intermediate = left_vectors * diag(inverse_left) * ...
        left_vectors' * C;

    [right_vectors, right_values] = eig( ...
        (right_matrix + right_matrix') / 2);
    inverse_right = stable_diagonal_inverse(diag(right_values), ridge);
    fitted_rows = intermediate * right_vectors * diag(inverse_right);

    rank_count = size(U, 2);
    diagonal_weights = zeros(rank_count, 1);
    for row = 1:rank_count
        predictor = right_vectors(row, :);
        response = fitted_rows(row, :);
        denominator = predictor * predictor';
        if denominator > eps
            diagonal_weights(row) = ...
                (predictor * response') / denominator;
        end
    end
end

function inverse_values = stable_diagonal_inverse(values, ridge)
% 对特征值执行论文求逆步骤，并以显式阈值处理秩亏矩阵AA'。
    values = real(values(:));
    scale = max(max(abs(values)), 1);
    tolerance = ridge * scale;
    inverse_values = zeros(size(values));
    retained = abs(values) > tolerance;
    inverse_values(retained) = 1 ./ values(retained);
end
