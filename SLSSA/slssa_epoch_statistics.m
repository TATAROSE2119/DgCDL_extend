function statistics = slssa_epoch_statistics(X, n_epochs, options)
% SLSSA_EPOCH_STATISTICS Means and covariances of consecutive data epochs.
% X must be [variables x samples].

    arguments
        X double
        n_epochs (1, 1) double {mustBeInteger, mustBePositive}
        options struct
    end

    [n_variables, n_samples] = size(X);
    if n_samples < 2 * n_epochs
        error('slssa_epoch_statistics:TooFewSamples', ...
            'At least two samples per epoch are required.');
    end

    edges = round(linspace(0, n_samples, n_epochs + 1));
    means = zeros(n_variables, n_epochs);
    covariances = zeros(n_variables, n_variables, n_epochs);

    for epoch = 1:n_epochs
        indices = (edges(epoch) + 1):edges(epoch + 1);
        Xi = X(:, indices);
        means(:, epoch) = mean(Xi, 2);
        covariances(:, :, epoch) = regularized_covariance( ...
            Xi, options.covariance_ridge);
    end

    statistics.means = means;
    statistics.covariances = covariances;
    statistics.mean_average = mean(means, 2);
    statistics.covariance_average = mean(covariances, 3);
    statistics.global_mean = mean(X, 2);
    statistics.global_covariance = regularized_covariance( ...
        X, options.covariance_ridge);
    statistics.n_epochs = n_epochs;
    statistics.n_samples = n_samples;
    statistics.n_variables = n_variables;
    statistics.epoch_edges = edges;
end

function covariance = regularized_covariance(X, ridge)
    centered = X - mean(X, 2);
    denominator = max(size(X, 2) - 1, 1);
    covariance = (centered * centered.') / denominator;
    covariance = (covariance + covariance.') / 2;

    scale = trace(covariance) / max(size(covariance, 1), 1);
    if ~isfinite(scale) || scale <= 0
        scale = 1;
    end
    covariance = covariance + ridge * scale * eye(size(covariance));
end
