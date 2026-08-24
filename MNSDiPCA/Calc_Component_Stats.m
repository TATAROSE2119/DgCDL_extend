function [Stats_T2, Stats_SPE] = Calc_Component_Stats(Data, P, Lambda)
%CALC_COMPONENT_STATS Compute T2 and SPE statistics for residuals.
%
%   [Stats_T2, Stats_SPE] = Calc_Component_Stats(Data, P, Lambda)

    [N, ~] = size(Data);
    % Number of retained principal components
    k = size(P, 2);

    Lambda = Lambda(:);
    Lambda(Lambda < eps) = eps;
    Lambda_inv = diag(1 ./ Lambda(1:k));

    Stats_T2 = zeros(N, 1);
    Stats_SPE = zeros(N, 1);

    for i = 1:N
        x = Data(i, :)';
        t = P' * x;

        Stats_T2(i) = t' * Lambda_inv * t;

        e = x - P * t;
        Stats_SPE(i) = e' * e;
    end
end
