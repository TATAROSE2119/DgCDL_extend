function [reconstruction, features, H_statistic, SPE] = ...
        aenpsk_reconstruct(model, X)
% AENPSK_RECONSTRUCT 计算AE-NPSK重构值及论文式(10)--(11)统计量。
%
% 输入X及输出reconstruction均为“变量数 x 样本数”。

    centers = model.centers;
    q = model.width_squared;
    distance_squared = max(sum(centers .^ 2, 1).' + ...
        sum(X .^ 2, 1) - 2 * centers.' * X, 0);
    features = exp(-distance_squared ./ q);
    reconstruction = tanh(model.W * features + model.b);
    H_statistic = 1 ./ max(sum(features .^ 2, 1), realmin);
    SPE = sum((X - reconstruction) .^ 2, 1);
end
