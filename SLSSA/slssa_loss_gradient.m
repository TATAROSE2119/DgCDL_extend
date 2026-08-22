function [loss, gradient, selected_importance] = slssa_loss_gradient( ...
    B, statistics, regularizer, options)
% SLSSA_LOSS_GRADIENT SLSSA objective and Euclidean gradient.
%
% Implements the SSA loss in Eq. (8) and, when regularizer is nonempty,
% the asymmetric-SI surrogate in Eq. (12).

    n_epochs = statistics.n_epochs;
    mean_average = statistics.mean_average;
    covariance_average = statistics.covariance_average;
    stationary_dim = size(B, 1);

    projected_average = stabilize_projected_covariance( ...
        B * covariance_average * B.', options.projected_ridge);
    [inverse_average, logdet_average] = inverse_and_logdet( ...
        projected_average);

    loss = 0;
    gradient = zeros(size(B));

    for epoch = 1:n_epochs
        covariance_epoch = statistics.covariances(:, :, epoch);
        projected_epoch = stabilize_projected_covariance( ...
            B * covariance_epoch * B.', options.projected_ridge);
        [inverse_epoch, logdet_epoch] = inverse_and_logdet( ...
            projected_epoch);

        mean_delta = statistics.means(:, epoch) - mean_average;
        projected_delta = B * mean_delta;
        mean_outer = mean_delta * mean_delta.';

        loss = loss - logdet_epoch + logdet_average + ...
            projected_delta.' * inverse_average * projected_delta;

        gradient = gradient + 2 * (...
            inverse_average * B * mean_outer ...
            - inverse_average * B * mean_outer * B.' ...
                * inverse_average * B * covariance_average ...
            - inverse_epoch * B * covariance_epoch);
    end

    loss = loss / n_epochs;
    gradient = gradient / n_epochs + ...
        2 * inverse_average * B * covariance_average;

    selected_importance = zeros(size(B));
    if nargin >= 3 && ~isempty(regularizer)
        selected_importance = choose_asymmetric_importance(B, regularizer);
        difference = B - regularizer.B_old;
        loss = loss + options.lambda * sum( ...
            selected_importance .* difference.^2, 'all');
        gradient = gradient + 2 * options.lambda ...
            * selected_importance .* difference;
    end

    if ~isfinite(loss) || any(~isfinite(gradient), 'all')
        error('slssa_loss_gradient:NonFinite', ...
            'The SLSSA objective became non-finite. Increase covariance regularization.');
    end
end

function importance = choose_asymmetric_importance(B, regularizer)
    direction_score = (B - regularizer.B_old) .* ...
        (regularizer.B_observed_start - regularizer.B_old);
    use_observed = direction_score > 0;
    importance = regularizer.importance_opposite;
    importance(use_observed) = regularizer.importance_observed(use_observed);
end

function matrix = stabilize_projected_covariance(matrix, ridge)
    matrix = (matrix + matrix.') / 2;
    scale = trace(matrix) / max(size(matrix, 1), 1);
    if ~isfinite(scale) || scale <= 0
        scale = 1;
    end
    matrix = matrix + ridge * scale * eye(size(matrix));
end

function [inverse, logdet] = inverse_and_logdet(matrix)
    [factor, flag] = chol(matrix, 'lower');
    if flag ~= 0
        [vectors, values] = eig((matrix + matrix.') / 2);
        eigenvalues = max(real(diag(values)), eps);
        inverse = vectors * diag(1 ./ eigenvalues) * vectors.';
        logdet = sum(log(eigenvalues));
    else
        identity = eye(size(matrix));
        inverse = factor.' \ (factor \ identity);
        logdet = 2 * sum(log(diag(factor)));
    end
    inverse = (inverse + inverse.') / 2;
end
