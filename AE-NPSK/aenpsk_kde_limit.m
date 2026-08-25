function [limit, bandwidth] = aenpsk_kde_limit(values, alpha)
% AENPSK_KDE_LIMIT Gaussian KDE quantile without external toolboxes.
%
% The bandwidth follows the paper's Silverman form
%   h = 1.06 * sigma * n^(-0.2).
% The (1-alpha) quantile is obtained by bisection on the analytic Gaussian
% mixture CDF, using erfc from base MATLAB. This replaces ksdensity from the
% Statistics and Machine Learning Toolbox.

    values = double(values(:));
    values = values(isfinite(values));
    if isempty(values)
        error('aenpsk_kde_limit:EmptyInput', ...
            'Cannot estimate a KDE limit from an empty input.');
    end
    if ~isscalar(alpha) || ~isfinite(alpha) || alpha <= 0 || alpha >= 1
        error('aenpsk_kde_limit:InvalidAlpha', ...
            'alpha must be a finite scalar strictly between zero and one.');
    end

    bandwidth = 1.06 * std(values, 0) * numel(values) ^ (-0.2);
    if ~isfinite(bandwidth) || bandwidth <= eps
        bandwidth = max(abs(mean(values)) * 1e-3, 1e-8);
    end

    target_probability = 1 - alpha;
    lower_bound = min(values) - 8 * bandwidth;
    upper_bound = max(values) + 8 * bandwidth;
    tolerance = max(1e-10, ...
        1e-10 * max(abs([lower_bound, upper_bound])));

    for iteration = 1:100
        midpoint = 0.5 * (lower_bound + upper_bound);
        probability = gaussian_kde_cdf(midpoint, values, bandwidth);
        if probability < target_probability
            lower_bound = midpoint;
        else
            upper_bound = midpoint;
        end
        if upper_bound - lower_bound <= tolerance
            break;
        end
    end
    limit = 0.5 * (lower_bound + upper_bound);
end

function probability = gaussian_kde_cdf(point, values, bandwidth)
% GAUSSIAN_KDE_CDF Evaluate the equally weighted Gaussian mixture CDF.
    standardized = (point - values) / (sqrt(2) * bandwidth);
    probability = mean(0.5 * erfc(-standardized));
end
