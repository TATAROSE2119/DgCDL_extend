function [D_new, X_new] = dmcdl_incremental(D_prev, W_prev, Y, ...
    n_atoms, sparsity, n_iter, lambda_x)
%=========================================================
% Incremental learning (Mode k+1)
% Inputs:
%   D_prev, W_prev : previous dictionary and fixed weight matrix
%   Y              : [Y_{k+1}, Y_h] concatenated data
%   lambda_x       : kept for consistency with objective (OMP uses sparsity)
% Outputs:
%   D_new, X_new   : updated dictionary and codes
%=========================================================
% NOTE: W_prev is fixed during optimization; W_{k+1} is computed after training.

[~, ~] = size(Y);
D = D_prev;
W = W_prev;
if isempty(W)
    W = zeros(n_atoms);
elseif isvector(W) && numel(W) == n_atoms
    W = diag(W);
end
W(~isfinite(W)) = 0;
D_anchor = D_prev;   % fixed anchor for regularization

for it = 1:n_iter
    %#ok<NASGU> lambda_x  % kept for clarity; OMP uses sparsity

    % Step A: sparse coding (Eq. 21)
    X = omp(D, Y, sparsity);
    if any(~isfinite(X(:)))
        X(~isfinite(X)) = 0;
    end

    % Step B: dictionary block update (Eq. 23)
    G = (X * X') + W;
    if any(~isfinite(G(:)))
        G(~isfinite(G)) = 0;
    end
    reg = 1e-8 * max(1, trace(G) / max(n_atoms, 1));
    G = G + reg * eye(n_atoms);
    F = (Y * X') + D_anchor * W;

    rc = rcond(G);
    if ~isfinite(rc) || rc < 1e-12
        G = G + 1e-6 * eye(n_atoms);
        D = F * pinv(G);
    else
        D = F / G;
    end
    if any(~isfinite(D(:)))
        D(~isfinite(D)) = 0;
    end

    % Column normalization
    col_norm = sqrt(sum(D.^2, 1));
    col_norm(col_norm < 1e-12) = 1;
    D = D ./ col_norm;
end

D_new = D;
X_new = X;
end
