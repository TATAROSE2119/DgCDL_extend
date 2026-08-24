function Results = Online_Monitoring(X_test, Model, Stats, pre_normalized)
%ONLINE_MONITORING Online monitoring procedure (Algorithm 3).
%   If pre_normalized==true, X_test is assumed already normalized by
%   training mean/std, and this function will skip raw-space normalization.

    if nargin < 4
        pre_normalized = false;
    end

    if isempty(X_test)
        Results.T_phi = [];
        Results.T_c = [];
        return;
    end

    if pre_normalized
        X_test_norm = X_test;
    else
        mu_x = Model.mu_x;
        sigma_x = Model.sigma_x;
        sigma_x(sigma_x == 0) = 1;
        X_test_norm = (X_test - mu_x) ./ sigma_x;
    end

    X_test_phi_raw = Feature_Mapping(X_test_norm);
    sigma_phi = Model.sigma_phi;
    sigma_phi(sigma_phi == 0) = 1;
    X_test_phi = (X_test_phi_raw - Model.mu_phi) ./ sigma_phi;

    [N_test, ~] = size(X_test_phi);
    s = Model.s;

    % Construct unified Phi matrices based on training thresholds
    Phi_v = Construct_Unified_Phi(Model.P_v, Model.Lambda_v, Stats.Jth_Tv2, Stats.Jth_SPEv);
    Phi_c = Construct_Unified_Phi(Model.P_r, Model.Lambda_r, Stats.Jth_Tr2, Stats.Jth_SPEr);

    T_phi_list = zeros(N_test, 1);
    T_c_list   = zeros(N_test, 1);

    % From sample s+1 onward, since VAR(s) needs history
    for k = s+1 : N_test
        x_phi_k = X_test_phi(k, :)';

        % Latent variable at time k
        t_k = Model.W' * x_phi_k;

        % Build lagged latent vector from past s steps
        t_hist = [];
        for j = 1:s
            t_prev = Model.W' * X_test_phi(k - j, :)';
            t_hist = [t_hist; t_prev]; %#ok<AGROW>
        end
        t_pred = Model.Theta' * t_hist;

        % Residuals
        v_k = t_k - t_pred;
        e_k = x_phi_k - Model.P * t_k;

        % Mixed monitoring statistics
        T_phi_list(k) = v_k' * Phi_v * v_k;
        T_c_list(k)   = e_k' * Phi_c * e_k;
    end

    Results.T_phi = T_phi_list;
    Results.T_c = T_c_list;
end
