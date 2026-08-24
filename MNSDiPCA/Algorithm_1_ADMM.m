function [W_mat, P_mat, T_mat] = Algorithm_1_ADMM(X_phi, s, l, lambda1, rho_w, rho_beta)
%ALGORITHM_1_ADMM Solution of MNSDIPCA based on ADMM (Algorithm 1).
%
%   [W, P, T] = Algorithm_1_ADMM(X_phi, s, l, lambda1, rho_w, rho_beta)

    [N, M] = size(X_phi);
    if N <= s
        error('Algorithm_1_ADMM: sample size N=%d must be greater than lag s=%d.', N, s);
    end

    X = X_phi;

    % Build Y and lagged Z_j blocks for covariance precomputation
    Y = X(s+1:end, :);        % (N-s) x M
    Z_list = cell(1, s);
    for j = 1:s
        Z_list{j} = X(j:end-s+j-1, :);   % (N-s) x M
    end

    % Precompute covariance matrices C_j = Y' * Z_j (M x M)
    Cov_Matrices = cell(1, s);
    for j = 1:s
        Cov_Matrices{j} = Y' * Z_list{j};
    end

    % Y'Y used to compute p
    Y_inner = Y' * Y;    % M x M

    W_mat = zeros(M, l);
    P_mat = zeros(M, l);

    for g = 1:l
        % Initializations
        w = randn(M, 1);
        w = w / max(norm(w), 1e-10);
        beta = ones(s, 1) / sqrt(s);
        D = eye(s);

        % ADMM auxiliary variables
        u_w = zeros(M, 1); 
        z_w = w;
        u_beta = zeros(s, 1); 
        z_beta = beta;

        max_iter = 50;
        for iter = 1:max_iter
            w_old = w;

            % --- Update w (Eq. 11, 12) ---
            G_beta = zeros(M, M);
            for j = 1:s
                G_beta = G_beta + Cov_Matrices{j} * beta(j);
            end
            Sym_G = G_beta + G_beta';

            LHS = 2 * rho_w * eye(M) - Sym_G;
            RHS = 2 * rho_w * (z_w - u_w);
            w = (LHS + 1e-6 * eye(M)) \ RHS;

            v = w + u_w;
            z_w = v / max(norm(v), 1e-10);
            u_w = u_w + w - z_w;

            % --- Update beta (Eq. 14, 15) ---
            H = zeros(s, 1);
            for j = 1:s
                H(j) = w' * Cov_Matrices{j} * w;
            end

            Term_inv = inv(lambda1 * D + rho_beta * eye(s));
            Term_rhs = 0.5 * H + rho_beta * (z_beta - u_beta);
            beta = Term_inv * Term_rhs;

            v_b = beta + u_beta;
            z_beta = v_b / max(norm(v_b), 1e-10);
            u_beta = u_beta + beta - z_beta;

            % --- Update D (Eq. 16) ---
            for k_d = 1:s
                D(k_d, k_d) = 1 / (abs(beta(k_d)) + 1e-6);
            end

            if norm(w - w_old) < 1e-3
                break;
            end
        end

        % Step 4: compute loading vector p_g (Source: 162)
        numerator = Y_inner * w;
        denominator = w' * Y_inner * w;
        if denominator <= 0
            p = numerator;
        else
            p = numerator / denominator;
        end

        W_mat(:, g) = w;
        P_mat(:, g) = p;

        % Step 5: Deflation of covariance matrices (Eq. 17)
        pw_T = p * w';
        wp_T = w * p';

        for j = 1:s
            C_old = Cov_Matrices{j};
            term1 = pw_T * C_old;
            term2 = C_old * wp_T;
            term3 = pw_T * C_old * wp_T;
            Cov_Matrices{j} = C_old - term1 - term2 + term3;
        end

        % Deflation of Y_inner = Y'Y using same structure
        term_y1 = pw_T * Y_inner;
        term_y2 = Y_inner * wp_T;
        term_y3 = pw_T * Y_inner * wp_T;
        Y_inner = Y_inner - term_y1 - term_y2 + term_y3;
    end

    % Final scores in original feature space
    T_mat = X * W_mat;
end

