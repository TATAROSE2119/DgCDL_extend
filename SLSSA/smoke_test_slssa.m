function report = smoke_test_slssa()
% SMOKE_TEST_SLSSA Fast synthetic test of the core implementation.
%
% This test does not read or modify any experimental dataset.  Run it before
% the full experiments to check MATLAB compatibility and numerical finiteness.

    rng(7, 'twister');
    n_variables = 8;
    n_samples = 400;
    training_modes = cell(3, 1);
    for mode_index = 1:3
        source = randn(n_variables, n_samples);
        source(5:end, :) = (1 + 0.15 * mode_index) * source(5:end, :);
        source(6, :) = source(6, :) + 0.5 * mode_index;
        mixing = eye(n_variables) + 0.02 * randn(n_variables);
        training_modes{mode_index} = mixing * source;
    end

    options.stationary_dim = 3;
    options.n_epochs = 10;
    options.max_iter = 40;
    options.lambda = 0.1;
    options.verbose = false;
    model = slssa_fit(training_modes, options);
    scores = slssa_t2_statistic(training_modes{end}, model);
    [control_limit, kde_details] = slssa_kde_control_limit(scores, 0.99);

    report.finite_projection = all(isfinite(model.B), 'all');
    report.finite_scores = all(isfinite(scores));
    report.orthogonality_error = norm( ...
        model.B * model.B.' - eye(options.stationary_dim), 'fro');
    report.control_limit = control_limit;
    report.threshold_method = kde_details.method;
    report.passed = report.finite_projection && report.finite_scores && ...
        isfinite(control_limit) && report.orthogonality_error < 1e-4;

    if ~report.passed
        error('smoke_test_slssa:Failed', ...
            'SLSSA smoke test failed; inspect the returned diagnostics.');
    end
    fprintf(['SLSSA smoke test passed: orthogonality error %.3e, ' ...
        'control limit %.6g (%s).\n'], report.orthogonality_error, ...
        report.control_limit, report.threshold_method);
end
