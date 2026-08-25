function model = aenpsk_fit(X, user_options, eips_result)
% AENPSK_FIT 训练论文式(7)--(9)定义的AE-NPSK模型。
%
% 输入：
%   X            - d x N正常训练数据，建议缩放至tanh有效区间；
%   user_options - 可选参数结构体；
%   eips_result  - 可选的预计算EIPS结果，多次随机初始化时用于复用中心。
%
% 输出：
%   model - 包含RBF中心、可学习宽度、解码器参数和训练历史。

    if nargin < 2
        user_options = struct();
    end
    options = aenpsk_default_options(user_options);
    if nargin < 3 || isempty(eips_result)
        eips_result = aenpsk_eips(X, options);
    end

    rng(options.seed, 'twister');
    [n_features, n_samples] = size(X);
    centers = eips_result.centers;
    n_centers = size(centers, 2);

    initial_width_squared = initialize_widths(X, centers, ...
        eips_result.selected_indices, eips_result.n_neighbors, ...
        options.min_width_squared);
    rho = inverse_softplus(initial_width_squared - ...
        options.min_width_squared);
    % 论文采用神经网络随机初始化并重复十次。这里使用Xavier均匀初始化
    % 解码权重，并在局部邻域宽度初值上施加轻微随机扰动。
    xavier_limit = sqrt(6 / (n_centers + n_features));
    W = (2 * rand(n_features, n_centers) - 1) * xavier_limit;
    b = zeros(n_features, 1);
    rho = rho + 0.05 * randn(size(rho));

    mW = zeros(size(W)); vW = zeros(size(W));
    mb = zeros(size(b)); vb = zeros(size(b));
    mr = zeros(size(rho)); vr = zeros(size(rho));
    step = 0;
    loss_history = nan(options.max_epochs, 1);
    best_loss = inf;
    best_epoch = 0;
    best_parameters = struct('W', W, 'b', b, 'rho', rho);
    stale_epochs = 0;

    for epoch = 1:options.max_epochs
        order = randperm(n_samples);
        accumulated_loss = 0;

        for start_index = 1:options.batch_size:n_samples
            batch_indices = order(start_index:min( ...
                start_index + options.batch_size - 1, n_samples));
            X_batch = X(:, batch_indices);
            batch_n = size(X_batch, 2);
            q = width_squared(rho, options.min_width_squared);
            [H_batch, distance_squared] = ...
                rbf_features(centers, X_batch, q);
            reconstruction = tanh(W * H_batch + b);
            residual = reconstruction - X_batch;
            batch_loss = 0.5 * sum(residual(:) .^ 2) / batch_n;
            accumulated_loss = accumulated_loss + batch_loss * batch_n;

            dZ = residual .* (1 - reconstruction .^ 2) / batch_n;
            dW = dZ * H_batch.';
            db = sum(dZ, 2);
            dH = W.' * dZ;
            dq = sum(dH .* H_batch .* distance_squared ./ (q .^ 2), 2);
            drho = dq .* sigmoid(rho);

            [dW, db, drho] = clip_gradients( ...
                dW, db, drho, options.gradient_clip);
            step = step + 1;
            [W, mW, vW] = adam_update(W, dW, mW, vW, step, options);
            [b, mb, vb] = adam_update(b, db, mb, vb, step, options);
            [rho, mr, vr] = adam_update(rho, drho, mr, vr, step, options);
        end

        epoch_loss = accumulated_loss / n_samples;
        loss_history(epoch) = epoch_loss;
        if epoch_loss < best_loss - options.early_stop_min_delta
            best_loss = epoch_loss;
            best_epoch = epoch;
            best_parameters = struct('W', W, 'b', b, 'rho', rho);
            stale_epochs = 0;
        else
            stale_epochs = stale_epochs + 1;
        end

        if options.verbose && (epoch == 1 || mod(epoch, 25) == 0)
            fprintf('  AE-NPSK epoch %d/%d, loss=%.8f\n', ...
                epoch, options.max_epochs, epoch_loss);
        end
        if stale_epochs >= options.early_stop_patience
            break;
        end
    end

    model = struct();
    model.centers = centers;
    model.width_squared = width_squared(best_parameters.rho, ...
        options.min_width_squared);
    model.W = best_parameters.W;
    model.b = best_parameters.b;
    model.options = options;
    model.eips = eips_result;
    model.training_loss = loss_history(1:epoch);
    model.best_loss = best_loss;
    model.best_epoch = best_epoch;
    model.n_features = n_features;
    model.n_centers = n_centers;
end

function initial_q = initialize_widths( ...
        X, centers, center_indices, k, minimum_q)
    query_k = min(k, size(X, 2) - 1);
    [~, positive_distances] = aenpsk_knnsearch( ...
        X.', centers.', query_k, center_indices(:));
    initial_q = median(positive_distances .^ 2, 2);
    fallback = median(initial_q(isfinite(initial_q) & initial_q > 0));
    if isempty(fallback) || ~isfinite(fallback)
        fallback = 1;
    end
    initial_q(~isfinite(initial_q) | initial_q <= 0) = fallback;
    initial_q = max(initial_q, minimum_q * 10);
end

function [H, distance_squared] = rbf_features(centers, X, q)
    center_norms = sum(centers .^ 2, 1).';
    sample_norms = sum(X .^ 2, 1);
    distance_squared = max(center_norms + sample_norms - 2 * centers.' * X, 0);
    H = exp(-distance_squared ./ q);
end

function q = width_squared(rho, minimum_q)
    q = minimum_q + softplus(rho);
end

function value = softplus(x)
    value = max(x, 0) + log1p(exp(-abs(x)));
end

function rho = inverse_softplus(value)
    value = max(value, eps);
    rho = value + log(-expm1(-value));
end

function value = sigmoid(x)
    value = 1 ./ (1 + exp(-x));
end

function [g1, g2, g3] = clip_gradients(g1, g2, g3, threshold)
    if isempty(threshold) || ~isfinite(threshold) || threshold <= 0
        return;
    end
    total_norm = sqrt(sum(g1(:) .^ 2) + sum(g2(:) .^ 2) + ...
        sum(g3(:) .^ 2));
    if total_norm > threshold
        scale = threshold / total_norm;
        g1 = g1 * scale;
        g2 = g2 * scale;
        g3 = g3 * scale;
    end
end

function [parameter, first_moment, second_moment] = ...
        adam_update(parameter, gradient, first_moment, second_moment, ...
        step, options)
    first_moment = options.beta1 * first_moment + ...
        (1 - options.beta1) * gradient;
    second_moment = options.beta2 * second_moment + ...
        (1 - options.beta2) * (gradient .^ 2);
    corrected_first = first_moment / (1 - options.beta1 ^ step);
    corrected_second = second_moment / (1 - options.beta2 ^ step);
    parameter = parameter - options.learning_rate * corrected_first ./ ...
        (sqrt(corrected_second) + options.adam_epsilon);
end
