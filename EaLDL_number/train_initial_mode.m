function [D_final, Omega, D_trajectory] = train_initial_mode(Y, p)
%TRAIN_INITIAL_MODE EaLDL initial modeling on a single mode (Algorithm 1).
%   [D_final, Omega, D_trajectory] = TRAIN_INITIAL_MODE(Y, p) learns a
%   dictionary from data Y (features x samples) using sparse coding +
%   closed-form dictionary updates, and computes element-wise importance
%   Omega following the EaLDL gradient-based path integral.

    [m, M] = size(Y);
    K = p.K;

    % Random initialization of dictionary D0
    D = randn(m, K);
    D = normcol(D);

    D_trajectory = cell(p.iter + 1, 1);
    D_trajectory{1} = D;  % record D0

    accumulated_grad_integral = zeros(size(D));  % numerator integral term

    for k = 1:p.iter
        D_old = D;

        % Step 1: sparse coding with OMP (features x samples)
        X = omp_batch(D, Y, p.T);  % [K x M]

        % Step 2: closed-form dictionary update
        % D_new = Y * X' * inv(X * X' + eps * I_K)
        XXt = X * X';  % [K x K]
        D_new = (Y * X') / (XXt + 1e-6 * eye(K));
        D = normcol(D_new);

        % Step 3: gradient accumulation for importance (reconstruction loss only)
        % Gradient at previous D_old:
        %   Grad = 2 * (D_old * X - Y) * X'
        Grad = 2 * (D_old * X - Y) * X';

        delta_D = D - D_old;
        accumulated_grad_integral = accumulated_grad_integral + (delta_D .* Grad);

        D_trajectory{k + 1} = D;
    end  

    D_final = D;
    D_0     = D_trajectory{1};

    % Step 6: element-wise importance Omega
    denominator = (D_final - D_0).^2 + p.xi;
    Omega = -accumulated_grad_integral ./ denominator;

    % Ensure non-negative importance
    Omega = max(Omega, 0);
end

