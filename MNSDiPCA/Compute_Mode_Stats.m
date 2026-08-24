function Stats = Compute_Mode_Stats(Model, X_normal, prob)
%COMPUTE_MODE_STATS Compute control limits using normal data only.
%   Stats = Compute_Mode_Stats(Model, X_normal, prob)
%   This uses the trained model (W, P, Theta, P_v/P_r, Lambda_v/Lambda_r)
%   and estimates KDE-based limits from normal samples of one mode.

    if nargin < 3 || isempty(prob)
        prob = 0.99;
    end

    if isempty(X_normal)
        error('Compute_Mode_Stats: X_normal is empty.');
    end

    % Normalize by training mean/std from the model
    mu_x = Model.mu_x;
    sigma_x = Model.sigma_x;
    sigma_x(sigma_x < 1e-6) = 1;
    X_norm = (X_normal - mu_x) ./ sigma_x;

    % Feature mapping and normalization
    X_phi_raw = Feature_Mapping(X_norm);
    mu_phi = Model.mu_phi;
    sigma_phi = Model.sigma_phi;
    sigma_phi(sigma_phi < 1e-6) = 1;
    X_phi = (X_phi_raw - mu_phi) ./ sigma_phi;

    s = Model.s;
    if size(X_phi, 1) <= s
        error('Compute_Mode_Stats: not enough samples for lag s.');
    end

    % Latent variables and residuals
    T = X_phi * Model.W;
    [T_target, T_lagged] = Construct_Lagged_Matrix(T, s);
    T_pred = T_lagged * Model.Theta;
    V = T_target - T_pred;

    X_phi_cut = X_phi(s+1:end, :);
    E = X_phi_cut - T_target * Model.P';

    % Dynamic residual components
    [Tr_Tv2, Tr_SPEv] = Calc_Component_Stats(V, Model.P_v, Model.Lambda_v);
    Stats.Jth_Tv2  = kde_threshold(Tr_Tv2,  prob);
    Stats.Jth_SPEv = kde_threshold(Tr_SPEv, prob);

    % Static residual components
    [Tr_Tr2, Tr_SPEr] = Calc_Component_Stats(E, Model.P_r, Model.Lambda_r);
    Stats.Jth_Tr2  = kde_threshold(Tr_Tr2,  prob);
    Stats.Jth_SPEr = kde_threshold(Tr_SPEr, prob);

    % Mixed statistics
    Phi_v = Construct_Unified_Phi(Model.P_v, Model.Lambda_v, Stats.Jth_Tv2, Stats.Jth_SPEv);
    Phi_c = Construct_Unified_Phi(Model.P_r, Model.Lambda_r, Stats.Jth_Tr2, Stats.Jth_SPEr);

    Tr_T_phi = Calc_Quadratic_Form(V, Phi_v);
    Tr_T_c   = Calc_Quadratic_Form(E, Phi_c);

    Stats.Thresh_T_phi = kde_threshold(Tr_T_phi, prob);
    Stats.Thresh_T_c   = kde_threshold(Tr_T_c,   prob);
end

function th = kde_threshold(data, prob)
%KDE_THRESHOLD Estimate threshold by KDE CDF and inverse lookup.
    data = data(:);
    data = data(isfinite(data));
    if isempty(data)
        error('kde_threshold: empty or invalid data.');
    end

    [cdf_vals, xi] = ksdensity(data, 'Function', 'cdf');
    [cdf_vals, idx] = sort(cdf_vals);
    xi = xi(idx);
    [cdf_vals, uniq_idx] = unique(cdf_vals);
    xi = xi(uniq_idx);

    th = interp1(cdf_vals, xi, prob, 'linear', 'extrap');
end
