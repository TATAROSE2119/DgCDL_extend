function model = slssa_fit(training_modes, user_options)
% SLSSA_FIT Sequentially learn a stationary subspace across operating modes.
%
% training_modes{k} must contain variables in rows and samples in columns.
% The implementation follows Algorithms 1-2 of the SLSSA paper.  Because
% the authors did not publish code, the default opposite initial point is the
% mirror of the observed start about the current optimum.  The literal text
% formula remains available through options.opposite_initialization.

    if nargin < 2
        user_options = struct();
    end
    options = slssa_resolve_options(user_options);
    validate_training_modes(training_modes, options);

    rng(options.random_seed, 'twister');
    n_modes = numel(training_modes);
    n_variables = size(training_modes{1}, 1);
    stationary_dim = options.stationary_dim;

    statistics = cell(n_modes, 1);
    B_history = cell(n_modes, 1);
    observed_importance = cell(n_modes, 1);
    opposite_importance = cell(n_modes, 1);
    observed_info = cell(n_modes, 1);
    opposite_info = cell(n_modes, 1);

    B_previous = random_row_orthonormal(stationary_dim, n_variables);
    importance_state = [];

    for mode_index = 1:n_modes
        X = training_modes{mode_index};
        statistics{mode_index} = slssa_epoch_statistics( ...
            X, options.n_epochs, options);
        check_epoch_guideline(size(X, 2), n_variables, stationary_dim, ...
            options.n_epochs, mode_index);

        B_observed_start = B_previous;
        if mode_index == 1
            regularizer = [];
        else
            regularizer.B_old = B_previous;
            regularizer.B_observed_start = importance_state.observed_start;
            regularizer.importance_observed = importance_state.observed;
            regularizer.importance_opposite = importance_state.opposite;
        end

        if options.verbose
            fprintf('SLSSA mode %d/%d: observed-side PAL optimization...\n', ...
                mode_index, n_modes);
        end
        [B_current, observed_path, observed_info{mode_index}] = ...
            slssa_pal_optimize(B_observed_start, statistics{mode_index}, ...
            regularizer, options);

        observed_importance{mode_index} = importance_from_path( ...
            observed_path, B_observed_start, B_current, options);

        % Mirror about the optimum to explore the unobserved side of every
        % parameter, as required by the asymmetric importance construction.
        switch options.opposite_initialization
            case 'mirror_optimum'
                B_opposite_start = 2 * B_current - B_observed_start;
            case 'paper_literal'
                B_opposite_start = 2 * B_observed_start - B_current;
            otherwise
                error('slssa_fit:InvalidOppositeInitialization', ...
                    'Unsupported opposite initialization rule.');
        end
        if options.verbose
            fprintf('SLSSA mode %d/%d: opposite-side PAL optimization...\n', ...
                mode_index, n_modes);
        end
        [B_opposite, opposite_path, opposite_info{mode_index}] = ...
            slssa_pal_optimize(B_opposite_start, statistics{mode_index}, ...
            regularizer, options);
        opposite_importance{mode_index} = importance_from_path( ...
            opposite_path, B_opposite_start, B_opposite, options);

        B_history{mode_index} = B_current;
        importance_state.observed_start = B_observed_start;
        importance_state.observed = observed_importance{mode_index};
        importance_state.opposite = opposite_importance{mode_index};
        B_previous = B_current;
    end

    final_statistics = statistics{end};
    model.method = 'SLSSA formula-level reproduction';
    model.B = B_previous;
    model.B_history = B_history;
    model.importance_observed = observed_importance;
    model.importance_opposite = opposite_importance;
    model.observed_optimizer_info = observed_info;
    model.opposite_optimizer_info = opposite_info;
    model.epoch_statistics = statistics;
    model.reference_mean = final_statistics.mean_average;
    model.reference_covariance = final_statistics.covariance_average;
    model.options = options;
end

function validate_training_modes(training_modes, options)
    if ~iscell(training_modes) || isempty(training_modes)
        error('slssa_fit:InvalidTrainingModes', ...
            'training_modes must be a nonempty cell array.');
    end
    n_variables = size(training_modes{1}, 1);
    if options.stationary_dim >= n_variables
        error('slssa_fit:InvalidStationaryDimension', ...
            'stationary_dim must be smaller than the number of variables.');
    end
    for mode_index = 1:numel(training_modes)
        X = training_modes{mode_index};
        if ~isnumeric(X) || ~ismatrix(X) || isempty(X) || ...
                size(X, 1) ~= n_variables || any(~isfinite(X), 'all')
            error('slssa_fit:InvalidTrainingMode', ...
                'Every training mode must be a finite variables-by-samples matrix.');
        end
        if size(X, 2) < options.n_epochs * 2
            error('slssa_fit:InsufficientSamples', ...
                'Mode %d needs at least two samples per epoch.', mode_index);
        end
    end
end

function B = random_row_orthonormal(n_rows, n_columns)
    [orthonormal_columns, ~] = qr(randn(n_columns, n_rows), 0);
    B = orthonormal_columns.';
end

function importance = importance_from_path(path_decrease, start, finish, options)
    importance = max(path_decrease, 0) ./ ((start - finish).^2 + options.xi);
    importance(~isfinite(importance)) = options.importance_cap;
    importance = min(importance, options.importance_cap);
end

function check_epoch_guideline(n_samples, n_variables, stationary_dim, ...
        n_epochs, mode_index)
% Paper guideline: (m-d)/2+2 < N < n/[d(m-d)].
    lower_bound = (n_variables - stationary_dim) / 2 + 2;
    upper_bound = n_samples / (stationary_dim * ...
        (n_variables - stationary_dim));
    if ~(n_epochs > lower_bound && n_epochs < upper_bound)
        warning('slssa_fit:EpochGuideline', ...
            ['Mode %d uses %d epochs; the paper guideline is %.2f < N < %.2f. ' ...
             'This is a guideline rather than a hard constraint.'], ...
            mode_index, n_epochs, lower_bound, upper_bound);
    end
end
