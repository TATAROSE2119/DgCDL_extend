function slssa_fcc_results = run_slssa_fcc(user_options)
% RUN_SLSSA_FCC Reproduce SLSSA on the three-mode FCC/cuihua dataset.
%
% Fault intervals are inherited unchanged from the current monitoring code:
% M1 790-919, M2 925-941 and M3 713-766 (inclusive, one-based).

    if nargin < 1
        user_options = struct();
    end
    this_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(this_directory);
    data_root = fullfile(project_root, 'DgCDL', 'cuihua');
    output_root = fullfile(this_directory, 'results', 'FCC');
    if exist(data_root, 'dir') ~= 7
        error('run_slssa_fcc:DataNotFound', ...
            'Cannot find FCC/cuihua data at %s.', data_root);
    end
    if ~exist(output_root, 'dir')
        mkdir(output_root);
    end

    options = slssa_resolve_options(user_options);
    n_modes = 3;
    fault_ranges = [790 919; 925 941; 713 766];
    training_modes = cell(n_modes, 1);
    test_modes = cell(n_modes, 1);
    scalers = cell(n_modes, 1);

    fprintf('Loading FCC/cuihua training and test modes...\n');
    for mode_index = 1:n_modes
        train_path = fullfile(data_root, ...
            sprintf('data_selected_F%d.mat', mode_index));
        test_path = fullfile(data_root, ...
            sprintf('test_data_F%d.mat', mode_index));
        train_raw = load_named_matrix(train_path, 'data_selected');
        test_raw = load_named_matrix(test_path, 'test_data');
        [training_modes{mode_index}, scalers{mode_index}] = ...
            slssa_fit_scaler(train_raw);
        test_modes{mode_index} = slssa_apply_scaler( ...
            test_raw, scalers{mode_index});
        if fault_ranges(mode_index, 2) > size(test_raw, 2)
            error('run_slssa_fcc:FaultRangeOutsideData', ...
                'Fault interval for mode %d exceeds its test length.', mode_index);
        end
        fprintf('  M%d: train %d x %d, test %d x %d\n', mode_index, ...
            size(train_raw, 1), size(train_raw, 2), ...
            size(test_raw, 1), size(test_raw, 2));
    end

    model = slssa_fit(training_modes, options);
    training_scores = slssa_t2_statistic(training_modes{end}, model);
    [control_limit, kde_details] = slssa_kde_control_limit( ...
        training_scores, options.confidence);

    scores = [];
    labels = [];
    mode_boundaries = zeros(n_modes, 1);
    global_fault_spans = zeros(n_modes, 2);
    fdr = zeros(n_modes, 1);
    far = zeros(n_modes, 1);

    for mode_index = 1:n_modes
        mode_scores = slssa_t2_statistic(test_modes{mode_index}, model);
        mode_labels = zeros(1, numel(mode_scores));
        mode_labels(fault_ranges(mode_index, 1): ...
            fault_ranges(mode_index, 2)) = 1;
        fdr(mode_index) = mean(mode_scores(mode_labels == 1) > control_limit);
        far(mode_index) = mean(mode_scores(mode_labels == 0) > control_limit);

        start_index = numel(scores) + 1;
        scores = [scores, mode_scores]; %#ok<AGROW>
        labels = [labels, mode_labels]; %#ok<AGROW>
        global_fault_spans(mode_index, :) = start_index - 1 + ...
            fault_ranges(mode_index, :);
        mode_boundaries(mode_index) = numel(scores);
        fprintf('  M%d: FDR %.4f, FAR %.4f\n', ...
            mode_index, fdr(mode_index), far(mode_index));
    end

    % Report the arithmetic mean across the three operating modes so that
    % every mode contributes equally, regardless of its fault duration or
    % number of normal samples. Keep sample-weighted values for auditing.
    overall_fdr = mean(fdr);
    overall_far = mean(far);
    sample_weighted_fdr = mean(scores(labels == 1) > control_limit);
    sample_weighted_far = mean(scores(labels == 0) > control_limit);
    fprintf('FCC three-mode mean: FDR %.4f, FAR %.4f, limit %.6g\n', ...
        overall_fdr, overall_far, control_limit);
    fprintf('FCC sample-weighted: FDR %.4f, FAR %.4f\n', ...
        sample_weighted_fdr, sample_weighted_far);

    row_names = {'M1'; 'M2'; 'M3'; 'Mean'};
    summary_table = table(row_names, [fdr; overall_fdr], ...
        [far; overall_far], 'VariableNames', {'Mode', 'FDR', 'FAR'});
    writetable(summary_table, fullfile(output_root, 'slssa_fcc_fdr_far.csv'));
    slssa_plot_fcc_dgcdl_style(scores, control_limit, mode_boundaries, ...
        global_fault_spans, fdr, far, overall_fdr, overall_far, ...
        fullfile(output_root, 'slssa_fcc_t2.png'), ...
        fullfile(output_root, 'slssa_fcc_t2.fig'), options.figure_visible);

    slssa_fcc_results.method = 'SLSSA';
    slssa_fcc_results.model = model;
    slssa_fcc_results.scalers = scalers;
    slssa_fcc_results.training_scores = training_scores;
    slssa_fcc_results.control_limit = control_limit;
    slssa_fcc_results.kde_details = kde_details;
    slssa_fcc_results.test_scores = scores;
    slssa_fcc_results.labels = labels;
    slssa_fcc_results.mode_boundaries = mode_boundaries;
    slssa_fcc_results.fault_ranges = fault_ranges;
    slssa_fcc_results.global_fault_spans = global_fault_spans;
    slssa_fcc_results.FDR = fdr;
    slssa_fcc_results.FAR = far;
    slssa_fcc_results.overall_FDR = overall_fdr;
    slssa_fcc_results.overall_FAR = overall_far;
    slssa_fcc_results.sample_weighted_FDR = sample_weighted_fdr;
    slssa_fcc_results.sample_weighted_FAR = sample_weighted_far;
    slssa_fcc_results.summary_table = summary_table;
    save(fullfile(output_root, 'slssa_fcc_results.mat'), ...
        'slssa_fcc_results', '-v7.3');
end

function matrix = load_named_matrix(path, variable_name)
    if exist(path, 'file') ~= 2
        error('run_slssa_fcc:FileNotFound', 'Missing file: %s', path);
    end
    contents = load(path, variable_name);
    if ~isfield(contents, variable_name)
        error('run_slssa_fcc:VariableNotFound', ...
            'Variable %s is missing from %s.', variable_name, path);
    end
    matrix = contents.(variable_name);
    if iscell(matrix)
        matrix = cell2mat(matrix);
    end
    if ~isnumeric(matrix) || ~ismatrix(matrix) || isempty(matrix)
        error('run_slssa_fcc:InvalidMatrix', ...
            '%s in %s is not a numeric matrix.', variable_name, path);
    end
    matrix = double(matrix);
    if size(matrix, 1) > size(matrix, 2)
        matrix = matrix.';
    end
end
