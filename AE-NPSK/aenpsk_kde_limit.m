function [limit, bandwidth] = aenpsk_kde_limit(values, alpha)
% AENPSK_KDE_LIMIT 按论文式(12)--(13)估计KDE控制限。
%
% 带宽采用论文给出的Silverman形式1.06*sigma*n^(-0.2)，Gaussian核，
% 返回(1-alpha)分位控制限。

    values = double(values(:));
    values = values(isfinite(values));
    if isempty(values)
        error('aenpsk_kde_limit:EmptyInput', '无法使用空统计量估计控制限。');
    end

    bandwidth = 1.06 * std(values, 0) * numel(values) ^ (-0.2);
    if ~isfinite(bandwidth) || bandwidth <= eps
        bandwidth = max(abs(mean(values)) * 1e-3, 1e-8);
    end
    limit = ksdensity(values, 1 - alpha, 'Function', 'icdf', ...
        'Kernel', 'normal', 'Bandwidth', bandwidth);
    if ~isfinite(limit)
        limit = quantile(values, 1 - alpha);
    end
end
