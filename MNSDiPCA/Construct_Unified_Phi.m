function Phi = Construct_Unified_Phi(P, Lambda, Jth_T2, Jth_SPE)
%CONSTRUCT_UNIFIED_PHI Build mixed monitoring matrix Phi (Eq. 23, 26).
%
%   Phi = (P * inv(Lambda) * P') / J_T2 + (I - P*P') / J_SPE

    if isempty(P) || isempty(Lambda)
        Phi = [];
        return;
    end

    [M, k] = size(P);
    Lambda = Lambda(:);
    if numel(Lambda) < k
        k = numel(Lambda);
        P = P(:, 1:k);
    end

    Lambda(Lambda < eps) = eps;
    Lambda_inv = diag(1 ./ Lambda(1:k));

    Part_T2 = P * Lambda_inv * P';
    Part_SPE = eye(M) - P * P';

    % Ideal theory: Part_T2 and Part_SPE are positive semi-definite, so
    % Phi should also be PSD and give non-negative quadratic forms.
    % To suppress numerical indefiniteness, we explicitly symmetrize Phi
    % and clip negative eigenvalues.
    Phi_raw = (Part_T2 / Jth_T2) + (Part_SPE / Jth_SPE);

    % Symmetrize
    Phi_raw = 0.5 * (Phi_raw + Phi_raw');

    % Eigen-decomposition and eigenvalue clipping
    [U, S] = eig(Phi_raw);
    d = diag(S);
    d(d < 0) = 0;
    Phi = U * diag(d) * U';
end
