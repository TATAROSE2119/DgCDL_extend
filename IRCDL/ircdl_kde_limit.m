function [control_limit, details] = ircdl_kde_limit(residuals, confidence)
% IRCDL_KDE_LIMIT 使用KDE估计论文式(23)--(24)的分量控制限。

    values = residuals(:);
    values = values(isfinite(values));
    if isempty(values)
        error('ircdl_kde_limit:NoFiniteResiduals', ...
            '没有有限残差可用于控制限估计。');
    end
    if nargin < 2 || isempty(confidence)
        confidence = 0.99;
    end

    details = struct('method', 'empirical quantile fallback', ...
        'confidence', confidence, 'bandwidth', NaN);
    if exist('ksdensity', 'file') == 2 && numel(unique(values)) > 1
        try
            [control_limit, ~, bandwidth] = ksdensity(values, confidence, ...
                'Function', 'icdf', 'Kernel', 'normal', ...
                'Support', 'positive');
            if isfinite(control_limit) && control_limit >= 0
                details.method = 'Gaussian KDE (ksdensity icdf)';
                details.bandwidth = bandwidth;
                return;
            end
        catch exception
            details.fallback_reason = exception.message;
        end
    end

    sorted_values = sort(values);
    position = 1 + (numel(sorted_values) - 1) * confidence;
    lower_index = floor(position);
    upper_index = ceil(position);
    fraction = position - lower_index;
    control_limit = (1 - fraction) * sorted_values(lower_index) + ...
        fraction * sorted_values(upper_index);
    control_limit = max(control_limit, eps);
end
