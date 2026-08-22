function options = slssa_resolve_options(user_options)
% SLSSA_RESOLVE_OPTIONS Merge user settings with validated defaults.

    options = slssa_default_options();
    if nargin < 1 || isempty(user_options)
        user_options = struct();
    end
    if ~isstruct(user_options) || ~isscalar(user_options)
        error('slssa_resolve_options:InvalidOptions', ...
            'Options must be a scalar structure.');
    end

    known_fields = fieldnames(options);
    supplied_fields = fieldnames(user_options);
    for index = 1:numel(supplied_fields)
        name = supplied_fields{index};
        if ~ismember(name, known_fields)
            error('slssa_resolve_options:UnknownOption', ...
                'Unknown SLSSA option: %s.', name);
        end
        options.(name) = user_options.(name);
    end

    positive_integer_fields = {'stationary_dim', 'n_epochs', 'max_iter'};
    for index = 1:numel(positive_integer_fields)
        name = positive_integer_fields{index};
        value = options.(name);
        if ~isscalar(value) || ~isfinite(value) || value < 1 || value ~= fix(value)
            error('slssa_resolve_options:InvalidInteger', ...
                '%s must be a positive integer.', name);
        end
    end

    positive_fields = {'xi', 'beta', 'tol', 'orth_tol', 'eta_initial', ...
        'step_min', 'step_max', 'covariance_ridge', 'projected_ridge', ...
        'importance_cap'};
    for index = 1:numel(positive_fields)
        name = positive_fields{index};
        value = options.(name);
        if ~isscalar(value) || ~isfinite(value) || value <= 0
            error('slssa_resolve_options:InvalidPositiveValue', ...
                '%s must be a finite positive scalar.', name);
        end
    end
    if ~isscalar(options.lambda) || ~isfinite(options.lambda) || options.lambda < 0
        error('slssa_resolve_options:InvalidLambda', ...
            'lambda must be a finite nonnegative scalar.');
    end
    if ~isscalar(options.random_seed) || ~isfinite(options.random_seed) || ...
            options.random_seed < 0 || options.random_seed ~= fix(options.random_seed)
        error('slssa_resolve_options:InvalidRandomSeed', ...
            'random_seed must be a finite nonnegative integer.');
    end
    if ~(islogical(options.verbose) && isscalar(options.verbose))
        error('slssa_resolve_options:InvalidVerbose', ...
            'verbose must be a logical scalar.');
    end
    if options.step_min > options.step_max
        error('slssa_resolve_options:InvalidStepRange', ...
            'step_min cannot exceed step_max.');
    end
    if ~isscalar(options.confidence) || options.confidence <= 0 || ...
            options.confidence >= 1
        error('slssa_resolve_options:InvalidConfidence', ...
            'confidence must lie strictly between zero and one.');
    end
    if ~(ischar(options.figure_visible) || ...
            (isstring(options.figure_visible) && isscalar(options.figure_visible)))
        error('slssa_resolve_options:InvalidFigureVisibility', ...
            'figure_visible must be ''on'' or ''off''.');
    end
    options.figure_visible = char(options.figure_visible);
    if ~ismember(options.figure_visible, {'on', 'off'})
        error('slssa_resolve_options:InvalidFigureVisibility', ...
            'figure_visible must be ''on'' or ''off''.');
    end
    if ~(ischar(options.opposite_initialization) || ...
            (isstring(options.opposite_initialization) && ...
            isscalar(options.opposite_initialization)))
        error('slssa_resolve_options:InvalidOppositeInitialization', ...
            'opposite_initialization must be a character vector or string.');
    end
    options.opposite_initialization = char(options.opposite_initialization);
    if ~ismember(options.opposite_initialization, ...
            {'mirror_optimum', 'paper_literal'})
        error('slssa_resolve_options:InvalidOppositeInitialization', ...
            ['opposite_initialization must be ''mirror_optimum'' ' ...
             'or ''paper_literal''.']);
    end
end
