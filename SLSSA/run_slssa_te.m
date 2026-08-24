function slssa_te_results = run_slssa_te(user_options)
% RUN_SLSSA_TE Reproduce SLSSA on TE modes M1-M3 and faults 01-21.
%
% The protocol matches the current DgCDL TE experiment: 2000 normal
% training samples per mode and, for testing, 200 normal plus at most
% 1000 available fault samples per mode.  Columns 46, 50 and 53:end are
% removed before scaling.  Some TE files (notably fault 06) contain fewer
% than 1000 samples, so their FDR is evaluated using all available samples.

    if nargin < 1
        user_options = struct();
    end
    this_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(this_directory);
    data_root = fullfile(project_root, 'TE_data');
    output_root = fullfile(this_directory, 'results', 'TE');
    if exist(data_root, 'dir') ~= 7
        error('run_slssa_te:DataNotFound', ...
            'Cannot find TE_data at %s.', data_root);
    end
    if ~exist(output_root, 'dir')
        mkdir(output_root);
    end

    options = slssa_resolve_options(user_options);
    n_modes = 3;
    n_faults = 21;
    training_length = 2000;
    normal_test_length = 200;
    fault_test_length = 1000;
    training_modes = cell(n_modes, 1);
    scalers = cell(n_modes, 1);

    fprintf('Loading TE normal training data (M1-M3)...\n');
    for mode_index = 1:n_modes
        variable_name = sprintf('m%dd00', mode_index);
        path = fullfile(data_root, sprintf('M%d', mode_index), ...
            [variable_name '.mat']);
        raw = load_te_matrix(path, variable_name, training_length);
        [training_modes{mode_index}, scalers{mode_index}] = ...
            slssa_fit_scaler(raw);
        fprintf('  M%d: %d variables x %d samples\n', mode_index, ...
            size(raw, 1), size(raw, 2));
    end

    model = slssa_fit(training_modes, options);
    training_scores = slssa_t2_statistic(training_modes{end}, model);
    [control_limit, kde_details] = slssa_kde_control_limit( ...
        training_scores, options.confidence);

    fdr = zeros(n_faults, n_modes);
    far = zeros(n_faults, n_modes);
    fault_sample_counts = zeros(n_faults, n_modes);
    scores_by_fault = cell(n_faults, 1);
    labels_by_fault = cell(n_faults, 1);
    mode_boundaries_by_fault = cell(n_faults, 1);
    fault_spans_by_fault = cell(n_faults, 1);

    fprintf('Monitoring TE faults 01-21...\n');
    for fault_index = 1:n_faults
        sequence = [];
        labels = [];
        mode_boundaries = zeros(n_modes, 1);
        fault_spans = zeros(n_modes, 2);
        for mode_index = 1:n_modes
            normal = training_modes{mode_index}(:, 1:normal_test_length);
            variable_name = sprintf('m%dd%02d', mode_index, fault_index);
            path = fullfile(data_root, sprintf('M%d', mode_index), ...
                [variable_name '.mat']);
            fault_raw = load_te_matrix(path, variable_name, fault_test_length);
            n_fault_samples = size(fault_raw, 2);
            fault_sample_counts(fault_index, mode_index) = n_fault_samples;
            fault = slssa_apply_scaler(fault_raw, scalers{mode_index});
            mode_scores = slssa_t2_statistic([normal, fault], model);
            far(fault_index, mode_index) = mean( ...
                mode_scores(1:normal_test_length) > control_limit);
            fdr(fault_index, mode_index) = mean( ...
                mode_scores(normal_test_length + 1:end) > control_limit);

            segment_start = numel(sequence) + 1;
            sequence = [sequence, mode_scores]; %#ok<AGROW>
            labels = [labels, zeros(1, normal_test_length), ...
                ones(1, n_fault_samples)]; %#ok<AGROW>
            mode_boundaries(mode_index) = numel(sequence);
            fault_spans(mode_index, :) = [ ...
                segment_start + normal_test_length, numel(sequence)];
        end
        scores_by_fault{fault_index} = sequence;
        labels_by_fault{fault_index} = labels;
        mode_boundaries_by_fault{fault_index} = mode_boundaries;
        fault_spans_by_fault{fault_index} = fault_spans;
        fprintf('  Fault %02d: mean FDR %.4f, mean FAR %.4f\n', ...
            fault_index, mean(fdr(fault_index, :)), ...
            mean(far(fault_index, :)));

        slssa_plot_monitoring(sequence, control_limit, mode_boundaries, ...
            fault_spans, sprintf('SLSSA TE fault %02d', fault_index), ...
            fullfile(output_root, sprintf('slssa_te_fault%02d_t2.png', fault_index)), ...
            fullfile(output_root, sprintf('slssa_te_fault%02d_t2.fig', fault_index)), ...
            options.figure_visible);
    end

    fault_column = repelem((1:n_faults).', n_modes);
    mode_column = repmat({'M1'; 'M2'; 'M3'}, n_faults, 1);
    fdr_column = reshape(fdr.', [], 1);
    far_column = reshape(far.', [], 1);
    sample_count_column = reshape(fault_sample_counts.', [], 1);
    detail_table = table(fault_column, mode_column, sample_count_column, ...
        fdr_column, far_column, 'VariableNames', ...
        {'Fault', 'Mode', 'FaultSamples', 'FDR_SLSSA', 'FAR_SLSSA'});
    write_table_with_four_decimals(detail_table, ...
        fullfile(output_root, 'slssa_te_fdr_far.csv'), ...
        {'FDR_SLSSA', 'FAR_SLSSA'});

    % Export merge-ready detail tables matching the row layout of
    % DgCDL/grid_search_results/best_FDR_detail.csv and best_FAR_detail.csv.
    fdr_detail_table = table(fault_column, mode_column, fdr_column, ...
        'VariableNames', {'Fault', 'Mode', 'SLSSA'});
    far_detail_table = table(fault_column, mode_column, far_column, ...
        'VariableNames', {'Fault', 'Mode', 'SLSSA'});
    write_table_with_four_decimals(fdr_detail_table, ...
        fullfile(output_root, 'slssa_te_FDR_detail.csv'), {'SLSSA'});
    write_table_with_four_decimals(far_detail_table, ...
        fullfile(output_root, 'slssa_te_FAR_detail.csv'), {'SLSSA'});

    % Also provide a compact 21 faults x 3 modes representation.
    fault_ids = (1:n_faults).';
    fdr_21x3_table = array2table(fdr, ...
        'VariableNames', {'M1', 'M2', 'M3'});
    fdr_21x3_table = addvars(fdr_21x3_table, fault_ids, ...
        'Before', 1, 'NewVariableNames', 'Fault');
    far_21x3_table = array2table(far, ...
        'VariableNames', {'M1', 'M2', 'M3'});
    far_21x3_table = addvars(far_21x3_table, fault_ids, ...
        'Before', 1, 'NewVariableNames', 'Fault');
    write_table_with_four_decimals(fdr_21x3_table, ...
        fullfile(output_root, 'slssa_te_FDR_21x3.csv'), {'M1', 'M2', 'M3'});
    write_table_with_four_decimals(far_21x3_table, ...
        fullfile(output_root, 'slssa_te_FAR_21x3.csv'), {'M1', 'M2', 'M3'});

    summary_table = table({'SLSSA'}, mean(fdr, 'all'), std(fdr, 0, 'all'), ...
        mean(far, 'all'), std(far, 0, 'all'), ...
        'VariableNames', {'Method', 'Average_FDR', 'Std_FDR', ...
        'Average_FAR', 'Std_FAR'});
    write_table_with_four_decimals(summary_table, ...
        fullfile(output_root, 'slssa_te_summary.csv'), ...
        {'Average_FDR', 'Std_FDR', 'Average_FAR', 'Std_FAR'});
    fprintf('TE overall: FDR %.4f, FAR %.4f, limit %.6g\n', ...
        mean(fdr, 'all'), mean(far, 'all'), control_limit);

    slssa_te_results.method = 'SLSSA';
    slssa_te_results.model = model;
    slssa_te_results.scalers = scalers;
    slssa_te_results.training_scores = training_scores;
    slssa_te_results.control_limit = control_limit;
    slssa_te_results.kde_details = kde_details;
    slssa_te_results.scores_by_fault = scores_by_fault;
    slssa_te_results.labels_by_fault = labels_by_fault;
    slssa_te_results.mode_boundaries = mode_boundaries_by_fault;
    slssa_te_results.fault_spans = fault_spans_by_fault;
    slssa_te_results.fault_sample_counts = fault_sample_counts;
    slssa_te_results.FDR = fdr;
    slssa_te_results.FAR = far;
    slssa_te_results.average_FDR = mean(fdr, 'all');
    slssa_te_results.average_FAR = mean(far, 'all');
    slssa_te_results.detail_table = detail_table;
    slssa_te_results.fdr_detail_table = fdr_detail_table;
    slssa_te_results.far_detail_table = far_detail_table;
    slssa_te_results.fdr_21x3_table = fdr_21x3_table;
    slssa_te_results.far_21x3_table = far_21x3_table;
    slssa_te_results.summary_table = summary_table;
    slssa_te_results.training_length = training_length;
    slssa_te_results.normal_test_length = normal_test_length;
    slssa_te_results.fault_test_length = fault_test_length;
    save(fullfile(output_root, 'slssa_te_results.mat'), ...
        'slssa_te_results', '-v7.3');
end

function write_table_with_four_decimals(input_table, output_path, variable_names)
% 将指定的FDR/FAR列固定写为四位小数，不改变内存中的原始数值表。
    output_table = input_table;
    for index = 1:numel(variable_names)
        variable_name = variable_names{index};
        output_table.(variable_name) = compose('%.4f', ...
            input_table.(variable_name));
    end
    writetable(output_table, output_path);
end

function matrix = load_te_matrix(path, variable_name, maximum_length)
    if exist(path, 'file') ~= 2
        error('run_slssa_te:FileNotFound', 'Missing file: %s', path);
    end
    contents = load(path, variable_name);
    if ~isfield(contents, variable_name)
        error('run_slssa_te:VariableNotFound', ...
            'Variable %s is missing from %s.', variable_name, path);
    end
    X = double(contents.(variable_name));
    if size(X, 2) < 50
        error('run_slssa_te:UnexpectedDimension', ...
            'TE matrix %s has fewer than 50 columns.', path);
    end
    columns_to_remove = [46, 50, 53:size(X, 2)];
    X(:, columns_to_remove) = [];
    length_to_use = min(maximum_length, size(X, 1));
    if length_to_use < maximum_length
        warning('run_slssa_te:ShortSequence', ...
            ['%s contains %d samples; evaluating all available samples ', ...
             'instead of the requested %d.'], ...
            path, size(X, 1), maximum_length);
    end
    matrix = X(1:length_to_use, :).';
end
