function [control_limit, details] = slssa_kde_control_limit(scores, confidence)
% SLSSA_KDE_CONTROL_LIMIT Estimate the monitoring limit by one-dimensional KDE.

% Uses ksdensity when Statistics and Machine Learning Toolbox is available.
% Otherwise evaluates a Gaussian KDE CDF directly with base MATLAB.

    values = scores(:);
    values = values(isfinite(values));
    if isempty(values)
        error('slssa_kde_control_limit:NoFiniteScores', ...
            'At least one finite training statistic is required.');
    end
    if nargin < 2 || isempty(confidence)
        confidence = 0.99;
    end

    details.confidence = confidence;
    details.method = 'empirical quantile fallback';
    details.bandwidth = NaN;
    details.grid = [];
    details.cdf = [];

    if exist('ksdensity', 'file') == 2 && numel(unique(values)) > 1
        lower = min(values);
        upper = max(values);
        spread = max(upper - lower, eps);
        grid = linspace(max(0, lower - 0.05 * spread), ...
            upper + 0.2 * spread, 4096);
        try
            [cdf_values, grid, bandwidth] = ksdensity(values, grid, ...
                'Function', 'cdf', 'Support', 'positive');
            cdf_values = cummax(cdf_values);
            first_index = find(cdf_values >= confidence, 1, 'first');
            if isempty(first_index)
                control_limit = grid(end);
            elseif first_index == 1
                control_limit = grid(1);
            elseif cdf_values(first_index) <= ...
                    cdf_values(first_index - 1) + eps
                control_limit = grid(first_index);
            else
                control_limit = interp1( ...
                    cdf_values(first_index - 1:first_index), ...
                    grid(first_index - 1:first_index), confidence, 'linear');
            end
            details.method = 'Gaussian KDE (ksdensity)';
            details.bandwidth = bandwidth;
            details.grid = grid;
            details.cdf = cdf_values;
            return;
        catch exception
            warning('slssa_kde_control_limit:KDEFallback', ...
                'KDE failed (%s); using the empirical quantile.', exception.message);
        end
    end

    if numel(unique(values)) > 1
        sample_deviation = std(values, 0);
        bandwidth = 1.06 * sample_deviation * numel(values)^(-1 / 5);
        if isfinite(bandwidth) && bandwidth > eps
            lower = min(values);
            upper = max(values);
            grid = linspace(max(0, lower - 4 * bandwidth), ...
                upper + 4 * bandwidth, 4096);
            cdf_values = zeros(size(grid));
            chunk_size = 256;
            for first = 1:chunk_size:numel(grid)
                last = min(first + chunk_size - 1, numel(grid));
                standardized = (grid(first:last).' - values.') ...
                    / (sqrt(2) * bandwidth);
                cdf_values(first:last) = mean( ...
                    0.5 * (1 + erf(standardized)), 2).';
            end
            cdf_values = cummax(cdf_values);
            first_index = find(cdf_values >= confidence, 1, 'first');
            if isempty(first_index)
                control_limit = grid(end);
            elseif first_index == 1
                control_limit = grid(1);
            elseif cdf_values(first_index) <= ...
                    cdf_values(first_index - 1) + eps
                control_limit = grid(first_index);
            else
                control_limit = interp1( ...
                    cdf_values(first_index - 1:first_index), ...
                    grid(first_index - 1:first_index), confidence, 'linear');
            end
            details.method = 'Gaussian KDE (base MATLAB)';
            details.bandwidth = bandwidth;
            details.grid = grid;
            details.cdf = cdf_values;
            return;
        end
    end

    sorted_values = sort(values);
    position = 1 + (numel(sorted_values) - 1) * confidence;
    lower_index = floor(position);
    upper_index = ceil(position);
    fraction = position - lower_index;
    control_limit = (1 - fraction) * sorted_values(lower_index) + ...
        fraction * sorted_values(upper_index);
end
