function [D_final, Omega_new, D_trajectory] = train_continuous_update(Y_new, D_old_mode, Omega_star, p)
%TRAIN_CONTINUOUS_UPDATE EaLDL lifelong update on a new mode (Algorithm 2).
%   [D_final, Omega_new, D_trajectory] = TRAIN_CONTINUOUS_UPDATE(Y_new,
%   D_old_mode, Omega_star, p) performs element-wise dictionary updates
%   with surrogate loss constraint weighted by Omega_star, and computes
%   mode-specific importance Omega_new from the reconstruction loss.
%
%   Y_new      : [features x samples] data of the new mode
%   D_old_mode : dictionary learned from previous modes (used as D_start)
%   Omega_star : accumulated importance matrix Omega^{N,*} from history
%   p          : struct with fields K, T, xi, lambda2, iter

    D = D_old_mode;  % initialization as previous mode dictionary
    [m, K] = size(D);

    D_trajectory = cell(p.iter + 1, 1);
    D_trajectory{1} = D;

    accumulated_grad_integral = zeros(size(D));

    for k = 1:p.iter
        D_prev_iter = D;

        % Step 1: sparse coding (OMP) with current dictionary
        X = omp_batch(D, Y_new, p.T);  % [K x M]

        % Step 2: element-wise dictionary update under surrogate loss
        % Numerator: Y * X' + lambda2 * (Omega_star .* D_old_mode)
        Numerator = (Y_new * X') + (p.lambda2 * (Omega_star .* D_old_mode));

        % Denominator: diag(X*X') broadcasted + lambda2 * Omega_star
        XXt = X * X';                 % [K x K]
        diag_XXt = diag(XXt).';       % [1 x K]
        Denominator = repmat(diag_XXt, m, 1) + p.lambda2 * Omega_star;

        D_new = Numerator ./ (Denominator + 1e-8);  % avoid division by zero
        D = normcol(D_new);

        % Step 3: accumulate gradient of current-task reconstruction loss only
        Grad_recon = 2 * (D_prev_iter * X - Y_new) * X';

        delta_D = D - D_prev_iter;
        accumulated_grad_integral = accumulated_grad_integral + (delta_D .* Grad_recon);

        D_trajectory{k + 1} = D;
    end

    D_final = D;

    % Mode-specific importance Omega_new (Algorithm 2 output)
    D_start = D_trajectory{1};
    denominator_new = (D_final - D_start).^2 + p.xi;
    Omega_new = -accumulated_grad_integral ./ denominator_new;
    Omega_new = max(Omega_new, 0);
end

