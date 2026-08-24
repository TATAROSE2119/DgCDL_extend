function [X_seq, seg_info] = build_fault_test_sequence(fault_id, seg_len_normal, seg_len_fault)
%BUILD_FAULT_TEST_SEQUENCE Build cross-mode test sequence for a given fault.
%
%   [X_seq, seg_info] = build_fault_test_sequence(fault_id, seg_len_normal, seg_len_fault)
%
%   For fault `fault_id` (1..21), constructs test data in the form:
%   {Mode1 normal(seg_len_normal), Mode1 fault(seg_len_fault),
%    Mode2 normal(seg_len_normal), Mode2 fault(seg_len_fault),
%    Mode3 normal(seg_len_normal), Mode3 fault(seg_len_fault)}
%
%   using TE_data/M1,M2,M3 folders and load_tep_data for preprocessing.
%
%   X_seq  : [N_total x features] concatenated sequence
%   seg_info: struct with fields
%       .mode_id   : [num_segs x 1] mode index (1..3)
%       .is_fault  : [num_segs x 1] logical, 0=normal, 1=fault
%       .start_idx : [num_segs x 1] start index in X_seq (1-based)
%       .end_idx   : [num_segs x 1] end index in X_seq (1-based)

    num_modes = 3;

    % Preallocate segment info (2 segments per mode: normal + fault)
    max_segs = 2 * num_modes;
    mode_id   = zeros(max_segs, 1);
    is_fault  = false(max_segs, 1);
    start_idx = zeros(max_segs, 1);
    end_idx   = zeros(max_segs, 1);

    X_seq = [];
    seg_counter = 0;
    idx_start = 1;

    for mode = 1:num_modes
        folder_name = fullfile('TE_data', sprintf('M%d', mode));

        % ---------- normal segment ----------
        seg_counter = seg_counter + 1;
        mat_norm = fullfile(folder_name, sprintf('m%dd00.mat', mode));
        var_norm = sprintf('m%dd00', mode);
        Y_norm = load_tep_data(mat_norm, var_norm, seg_len_normal);  % [features x samples]
        X_norm = Y_norm.';  % [samples x features]
        n_norm = size(X_norm, 1);

        mode_id(seg_counter)   = mode;
        is_fault(seg_counter)  = false;
        start_idx(seg_counter) = idx_start;
        end_idx(seg_counter)   = idx_start + n_norm - 1;

        X_seq = [X_seq; X_norm]; %#ok<AGROW>
        idx_start = idx_start + n_norm;

        % ---------- fault segment ----------
        seg_counter = seg_counter + 1;
        mat_fault = fullfile(folder_name, sprintf('m%dd%02d.mat', mode, fault_id));
        var_fault = sprintf('m%dd%02d', mode, fault_id);
        Y_fault = load_tep_data(mat_fault, var_fault, seg_len_fault);
        X_fault = Y_fault.';
        n_fault = size(X_fault, 1);

        mode_id(seg_counter)   = mode;
        is_fault(seg_counter)  = true;
        start_idx(seg_counter) = idx_start;
        end_idx(seg_counter)   = idx_start + n_fault - 1;

        X_seq = [X_seq; X_fault]; %#ok<AGROW>
        idx_start = idx_start + n_fault;
    end

    % Trim to actual number of created segments
    mode_id   = mode_id(1:seg_counter);
    is_fault  = is_fault(1:seg_counter);
    start_idx = start_idx(1:seg_counter);
    end_idx   = end_idx(1:seg_counter);

    seg_info.mode_id   = mode_id;
    seg_info.is_fault  = is_fault;
    seg_info.start_idx = start_idx;
    seg_info.end_idx   = end_idx;
end
