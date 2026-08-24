function slssa_number_results = run_slssa_number(user_options)
% RUN_SLSSA_NUMBER Reproduce SLSSA on the five-mode numerical dataset.
%
% Usage:
%   results = run_slssa_number();
%   results = run_slssa_number(struct('lambda', 0.1, 'stationary_dim', 3));

    if nargin < 1
        user_options = struct();
    end
    this_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(this_directory);
    data_root = fullfile(project_root, 'number_data');
    output_root = fullfile(this_directory, 'results', 'number');
    assert_directory(data_root, 'numerical data');
    if ~exist(output_root, 'dir')
        mkdir(output_root);
    end

    options = slssa_resolve_options(user_options);
    % 数值实验默认显示生成的监测图；仍可通过
    % struct('figure_visible', 'off') 显式关闭图窗显示。
    if ~isfield(user_options, 'figure_visible')
        options.figure_visible = 'on';
    end
    n_modes = 5;
    training_modes = cell(n_modes, 1);
    scalers = cell(n_modes, 1);

    fprintf('Loading five numerical training modes...\n');
    for mode_index = 1:n_modes
        path = fullfile(data_root, sprintf('mode%d_train.mat', mode_index));
        raw = load_first_numeric_matrix(path);
        [training_modes{mode_index}, scalers{mode_index}] = ...
            slssa_fit_scaler(raw);
        fprintf('  M%d: %d variables x %d samples\n', mode_index, ...
            size(raw, 1), size(raw, 2));
    end

    model = slssa_fit(training_modes, options);
    training_scores_by_mode = cell(n_modes, 1);
    for mode_index = 1:n_modes
        training_scores_by_mode{mode_index} = ...
            slssa_t2_statistic(training_modes{mode_index}, model);
    end
    training_scores = [training_scores_by_mode{:}];
    [control_limit, kde_details] = slssa_kde_control_limit( ...
        training_scores, options.confidence);

    fprintf('Calculating Table 1 NMSE and PSD metrics...\n');
    [nmse_history, psd_history, aligned_B_history, reference_B_history] = ...
        calculate_table1_metrics(training_modes, model, options);
    average_nmse = mean(nmse_history);
    average_psd = mean(psd_history);
    fprintf('Table 1 metrics: average NMSE %.6f, average PSD %.4f deg\n', ...
        average_nmse, average_psd);

    scores = [];
    labels = [];
    mode_boundaries = zeros(n_modes, 1);
    fault_spans = zeros(n_modes, 2);
    fdr = zeros(n_modes, 1);
    far = zeros(n_modes, 1);

    fprintf('Monitoring numerical test data...\n');
    for mode_index = 1:n_modes
        normal_path = fullfile(data_root, ...
            sprintf('mode%d_test_normal.mat', mode_index));
        fault_path = fullfile(data_root, ...
            sprintf('mode%d_test_fault.mat', mode_index));
        normal = slssa_apply_scaler( ...
            load_first_numeric_matrix(normal_path), scalers{mode_index});
        fault = slssa_apply_scaler( ...
            load_first_numeric_matrix(fault_path), scalers{mode_index});
        mode_scores = slssa_t2_statistic([normal, fault], model);
        normal_scores = mode_scores(1:size(normal, 2));
        fault_scores = mode_scores(size(normal, 2) + 1:end);
        far(mode_index) = mean(normal_scores > control_limit);
        fdr(mode_index) = mean(fault_scores > control_limit);

        start_index = numel(scores) + 1;
        scores = [scores, mode_scores]; %#ok<AGROW>
        labels = [labels, zeros(1, size(normal, 2)), ...
            ones(1, size(fault, 2))]; %#ok<AGROW>
        fault_spans(mode_index, :) = [start_index + size(normal, 2), ...
            start_index + numel(mode_scores) - 1];
        mode_boundaries(mode_index) = numel(scores);
        fprintf('  M%d: FDR %.4f, FAR %.4f\n', ...
            mode_index, fdr(mode_index), far(mode_index));
    end

    overall_fdr = mean(scores(labels == 1) > control_limit);
    overall_far = mean(scores(labels == 0) > control_limit);
    fprintf('Overall: FDR %.4f, FAR %.4f, limit %.6g\n', ...
        overall_fdr, overall_far, control_limit);

    row_names = [arrayfun(@(value) sprintf('M%d', value), ...
        (1:n_modes).', 'UniformOutput', false); {'Overall'}];
    summary_table = table(row_names, [fdr; overall_fdr], ...
        [far; overall_far], 'VariableNames', {'Mode', 'FDR', 'FAR'});
    writetable(summary_table, fullfile(output_root, 'slssa_number_fdr_far.csv'));

    slssa_plot_monitoring(scores, control_limit, mode_boundaries, ...
        fault_spans, sprintf('SLSSA: FDR=%.2f%%, FAR=%.2f%%', ...
        overall_fdr * 100, overall_far * 100), ...
        fullfile(output_root, 'slssa_number_t2.png'), ...
        fullfile(output_root, 'slssa_number_t2.fig'), options.figure_visible);

    metric_history_table = table((2:n_modes).', nmse_history, psd_history, ...
        'VariableNames', {'Target_Mode', 'NMSE', 'PSD_deg'});
    writetable(metric_history_table, ...
        fullfile(output_root, 'slssa_number_nmse_psd_history.csv'));
    table1_slssa = table({'SLSSA'}, average_nmse, average_psd, ...
        'VariableNames', {'Method', 'NMSE', 'PSD_deg'});
    writetable(table1_slssa, ...
        fullfile(output_root, 'slssa_number_table1_metrics.csv'));
    table1_with_slssa = table( ...
        {'EaLDL'; 'GILDL'; 'DMCDL'; 'w/o Both'; 'w/o PSP'; 'w/o AAR'; ...
         'DgCDL'; 'SLSSA'}, ...
        [47.10; 24.22; 20.84; 13.81; 5.64; 21.59; 3.42; ...
         round(average_nmse, 2)], ...
        [6.46; 5.71; 2.19; 0.79; 0.30; 0.36; 0.23; ...
         round(average_psd, 2)], ...
        'VariableNames', {'Method', 'NMSE', 'PSD_deg'});
    writetable(table1_with_slssa, ...
        fullfile(output_root, 'table1_with_slssa.csv'));

    slssa_number_results.method = 'SLSSA';
    slssa_number_results.model = model;
    slssa_number_results.scalers = scalers;
    slssa_number_results.training_scores = training_scores;
    slssa_number_results.training_scores_by_mode = training_scores_by_mode;
    slssa_number_results.control_limit = control_limit;
    slssa_number_results.kde_details = kde_details;
    slssa_number_results.test_scores = scores;
    slssa_number_results.labels = labels;
    slssa_number_results.mode_boundaries = mode_boundaries;
    slssa_number_results.fault_spans = fault_spans;
    slssa_number_results.FDR = fdr;
    slssa_number_results.FAR = far;
    slssa_number_results.overall_FDR = overall_fdr;
    slssa_number_results.overall_FAR = overall_far;
    slssa_number_results.summary_table = summary_table;
    slssa_number_results.NMSE_history = nmse_history;
    slssa_number_results.PSD_history = psd_history;
    slssa_number_results.average_NMSE = average_nmse;
    slssa_number_results.average_PSD_deg = average_psd;
    slssa_number_results.aligned_B_history = aligned_B_history;
    slssa_number_results.reference_B_history = reference_B_history;
    slssa_number_results.metric_history_table = metric_history_table;
    slssa_number_results.table1_slssa = table1_slssa;
    slssa_number_results.table1_with_slssa = table1_with_slssa;
    save(fullfile(output_root, 'slssa_number_results.mat'), ...
        'slssa_number_results', '-v7.3');
end

function [nmse_history, psd_history, aligned_history, reference_history] = ...
        calculate_table1_metrics(training_modes, model, options)
% Adapt Table 1 metrics to a projection matrix.  SLSSA bases are invariant
% under row rotation/sign changes, so orthogonal Procrustes alignment is
% required before applying the paper's element-wise NMSE definition.

    n_modes = numel(training_modes);
    nmse_history = zeros(n_modes - 1, 1);
    psd_history = zeros(n_modes - 1, 1);
    aligned_history = model.B_history;
    reference_history = cell(n_modes, 1);
    epsilon = 1e-8;

    for mode_index = 2:n_modes
        previous_B = aligned_history{mode_index - 1};
        current_B = model.B_history{mode_index};
        [left_vectors, ~, right_vectors] = svd( ...
            previous_B * current_B.', 'econ');
        rotation = left_vectors * right_vectors.';
        aligned_current = rotation * current_B;
        aligned_history{mode_index} = aligned_current;
        nmse_history(mode_index - 1) = mean( ...
            ((aligned_current - previous_B).^2) ./ ...
            (previous_B.^2 + epsilon), 'all');

        reference_options = options;
        reference_options.lambda = 0;
        reference_options.verbose = false;
        reference_options.random_seed = options.random_seed + mode_index;
        reference_model = slssa_fit( ...
            {training_modes{mode_index}}, reference_options);
        reference_B = reference_model.B;
        reference_history{mode_index} = reference_B;

        updated_basis = orth(aligned_current.');
        reference_basis = orth(reference_B.');
        singular_values = svd(updated_basis.' * reference_basis);
        minimum_singular_value = min(singular_values);
        minimum_singular_value = min(max(minimum_singular_value, 0), 1);
        psd_history(mode_index - 1) = ...
            acos(minimum_singular_value) * 180 / pi;
        fprintf('  M%d -> M%d: NMSE %.6f, PSD %.4f deg\n', ...
            mode_index - 1, mode_index, ...
            nmse_history(mode_index - 1), psd_history(mode_index - 1));
    end
end

function matrix = load_first_numeric_matrix(path)
    if exist(path, 'file') ~= 2
        error('run_slssa_number:FileNotFound', 'Missing file: %s', path);
    end
    contents = load(path);
    names = fieldnames(contents);
    matrix = [];
    for index = 1:numel(names)
        value = contents.(names{index});
        if isnumeric(value) && ismatrix(value) && ~isempty(value)
            matrix = double(value);
            break;
        end
    end
    if isempty(matrix)
        error('run_slssa_number:NoNumericMatrix', ...
            'No numeric matrix found in %s.', path);
    end
    if size(matrix, 1) > size(matrix, 2)
        matrix = matrix.';
    end
end

function assert_directory(path, description)
    if exist(path, 'dir') ~= 7
        error('run_slssa_number:DirectoryNotFound', ...
            'Cannot find %s directory: %s', description, path);
    end
end
