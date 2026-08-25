function result = aenpsk_eips(X, options)
% AENPSK_EIPS 按论文式(4)--(6)选择边界与代表性内部样本。
%
% 输入：
%   X       - d x N正常训练样本；
%   options - aenpsk_default_options返回的参数。
%
% 输出：
%   result.centers、selected_indices、edge_indices、interior_indices、
%   local_scores和n_neighbors。

    arguments
        X double
        options struct
    end

    [~, n_samples] = size(X);
    if n_samples < 3
        error('aenpsk_eips:TooFewSamples', 'EIPS至少需要3个训练样本。');
    end

    if isempty(options.n_neighbors)
        % 论文写作k=5log10(N)，但没有说明整数化规则。采用不小于该值的
        % 最小偶数，使gamma=eta=0时仍可能取得l_i=0.5的内部点。
        k = ceil(options.neighbor_multiplier * log10(n_samples));
        if mod(k, 2) ~= 0
            k = k + 1;
        end
    else
        k = round(options.n_neighbors);
    end
    k = max(2, min(k, n_samples - 1));

    % Exclude each sample from its own neighbor set. This exact blockwise
    % implementation avoids the Statistics and Machine Learning Toolbox.
    [neighbor_indices, ~] = aenpsk_knnsearch( ...
        X.', X.', k, (1:n_samples).');
    local_scores = zeros(1, n_samples);

    for sample = 1:n_samples
        neighbors = neighbor_indices(sample, :);
        differences = X(:, neighbors) - X(:, sample);
        norms = sqrt(sum(differences .^ 2, 1));
        norms(norms < eps) = 1;
        unit_differences = differences ./ norms;
        normal_vector = sum(unit_differences, 2);

        % 论文式(5)印刷为x_ij^T*v_i^n，但切平面经过x_i，按照正文的
        % 几何定义应使用(x_ij-x_i)^T*v_i^n。默认采用几何一致形式，
        % 同时保留paper_absolute选项用于复核论文的字面公式。
        switch lower(string(options.eips_dot_product))
            case "difference"
                theta = sum(differences .* normal_vector, 1);
            case "paper_absolute"
                theta = sum(X(:, neighbors) .* normal_vector, 1);
            otherwise
                error('aenpsk_eips:UnknownDotProduct', ...
                    '未知EIPS点积定义：%s', options.eips_dot_product);
        end
        local_scores(sample) = mean(theta >= 0);
    end

    edge_mask = local_scores >= 1 - options.gamma - 10 * eps;
    interior_mask = abs(local_scores - 0.5) <= options.eta + 10 * eps;
    selected_mask = edge_mask | interior_mask;

    if ~any(selected_mask)
        error('aenpsk_eips:NoCriticalPatterns', ...
            '当前EIPS参数未选出任何关键样本，请检查gamma、eta或邻居数。');
    end

    result = struct();
    result.centers = X(:, selected_mask);
    result.selected_indices = find(selected_mask);
    result.edge_indices = find(edge_mask);
    result.interior_indices = find(interior_mask & ~edge_mask);
    result.local_scores = local_scores;
    result.n_neighbors = k;
    result.n_samples = n_samples;
    result.n_centers = sum(selected_mask);
end
