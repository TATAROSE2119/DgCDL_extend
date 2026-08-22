function options = slssa_default_options()
% SLSSA_DEFAULT_OPTIONS Default settings for the reproduced SLSSA method.
%
% The paper determines the stationary dimension with a Johansen test and
% tunes lambda on validation data.  This reproduction keeps both values
% explicit so that no fault-test data are used for model selection.

    options.stationary_dim = 3;
    options.n_epochs = 25;
    options.lambda = 1;
    options.xi = 1e-3;
    options.beta = 1;
    options.max_iter = 1000;
    options.tol = 1e-6;
    options.orth_tol = 1e-5;
    options.eta_initial = 10;
    options.step_min = 1e-6;
    options.step_max = 0.05;
    options.covariance_ridge = 1e-6;
    options.projected_ridge = 1e-9;
    options.importance_cap = 1e6;
    options.confidence = 0.99;
    options.random_seed = 42;
    options.opposite_initialization = 'mirror_optimum';
    options.verbose = true;
    options.figure_visible = 'off';
end
