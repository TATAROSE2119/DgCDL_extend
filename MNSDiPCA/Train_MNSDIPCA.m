function [Model, Stats] = Train_MNSDIPCA(X_curr, X_hist, s, l, lambda1, rho_w, rho_beta)
%TRAIN_MNSDIPCA Offline training procedure for MNSDIPCA (Algorithm 2).
%
%   [Model, Stats] = Train_MNSDIPCA(X_curr, X_hist, s, l, lambda1, rho_w, rho_beta)
%
%   X_curr : current mode data (Nc x m)
%   X_hist : replay / historical data (Nh x m), can be empty
%   s      : VAR order
%   l      : number of dynamic latent variables
%   lambda1, rho_w, rho_beta : ADMM penalties (Eq. 7 etc.)

    % Step 1: merge data and standardize by training mean/std
    if ~isempty(X_hist)
        X_K = [X_hist; X_curr];
    else
        X_K = X_curr;
    end

    mu_x = mean(X_K, 1);
    sigma_x = std(X_K, 0, 1);
    sigma_x(sigma_x < 1e-6) = 1;
    X_K_norm = (X_K - mu_x) ./ sigma_x;

    % Step 2: nonlinear feature mapping (Eq. 1)
    X_phi_raw = Feature_Mapping(X_K_norm);

    % Step 3: normalize high-dimensional features
    mu_phi = mean(X_phi_raw, 1);
    sigma_phi = std(X_phi_raw, 0, 1);
    sigma_phi(sigma_phi < 1e-6) = 1;
    X_phi_K = (X_phi_raw - mu_phi) ./ sigma_phi;

    % Step 4: run Algorithm 1 (ADMM) to get W, P, T
    [W, P, T] = Algorithm_1_ADMM(X_phi_K, s, l, lambda1, rho_w, rho_beta);

    % Step 5: build VAR model on T (Eq. 18-20)
    [T_target, T_lagged] = Construct_Lagged_Matrix(T, s);
    Theta = (T_lagged' * T_lagged) \ (T_lagged' * T_target);
    T_pred = T_lagged * Theta;
    V = T_target - T_pred;              % dynamic residuals (Eq. 21)

    % Step 6: static residual analysis (Eq. 24)
    X_phi_cut = X_phi_K(s+1:end, :);
    E = X_phi_cut - T_target * P';

    % PCA on static residuals, keep leading components
    num_static_pc = min(10, size(E, 2));
    [P_r, ~, Latent_r] = pca(E, 'NumComponents', num_static_pc);

    % Step 7: PCA on dynamic residuals
    [P_v, ~, Latent_v] = pca(V);

    % Store model parameters
    Model.W = W;
    Model.P = P;
    Model.Theta = Theta;
    Model.P_r = P_r;
    Model.Lambda_r = Latent_r;
    Model.P_v = P_v;
    Model.Lambda_v = Latent_v;
    Model.mu_x = mu_x;
    Model.sigma_x = sigma_x;
    Model.mu_phi = mu_phi;
    Model.sigma_phi = sigma_phi;
    Model.s = s;

    % Step 8: compute thresholds for mixed statistics (Eq. 21–26)
    % 1) Dynamic residuals: T_v^2 and SPE_v
    [Tr_Tv2, Tr_SPEv] = Calc_Component_Stats(V, P_v, Latent_v);
    Jth_Tv2  = kde_threshold(Tr_Tv2,  0.99);
    Jth_SPEv = kde_threshold(Tr_SPEv, 0.99);

    % 2) Static residuals: T_r^2 and SPE_r
    [Tr_Tr2, Tr_SPEr] = Calc_Component_Stats(E, P_r, Latent_r);
    Jth_Tr2  = kde_threshold(Tr_Tr2,  0.99);
    Jth_SPEr = kde_threshold(Tr_SPEr, 0.99);

    % Save sub-thresholds for constructing Phi_v / Phi_c
    Stats.Jth_Tv2  = Jth_Tv2;
    Stats.Jth_SPEv = Jth_SPEv;
    Stats.Jth_Tr2  = Jth_Tr2;
    Stats.Jth_SPEr = Jth_SPEr;

    % Build unified Phi matrices for training mixture statistics
    Phi_v = Construct_Unified_Phi(P_v, Latent_v, Jth_Tv2,  Jth_SPEv);
    Phi_c = Construct_Unified_Phi(P_r, Latent_r, Jth_Tr2,  Jth_SPEr);

    % Mixed indices on training set and 99% control limits
    Tr_T_phi = Calc_Quadratic_Form(V, Phi_v);
    Tr_T_c   = Calc_Quadratic_Form(E, Phi_c);

    Stats.Thresh_T_phi = kde_threshold(Tr_T_phi, 0.99);
    Stats.Thresh_T_c   = kde_threshold(Tr_T_c,   0.99);
end

function th = kde_threshold(data, prob)
%KDE_THRESHOLD Estimate threshold by KDE CDF and inverse lookup.
    data = data(:);
    data = data(isfinite(data));
    if isempty(data)
        error('kde_threshold: empty or invalid data.');
    end

    % KDE CDF estimation
    [cdf_vals, xi] = ksdensity(data, 'Function', 'cdf');

    % Ensure monotonic CDF for interpolation
    [cdf_vals, idx] = sort(cdf_vals);
    xi = xi(idx);
    [cdf_vals, uniq_idx] = unique(cdf_vals);
    xi = xi(uniq_idx);

    th = interp1(cdf_vals, xi, prob, 'linear', 'extrap');
end
