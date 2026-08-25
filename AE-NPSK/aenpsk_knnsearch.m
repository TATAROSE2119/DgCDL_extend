function [neighbor_indices, neighbor_distances] = aenpsk_knnsearch( ...
        reference_samples, query_samples, n_neighbors, excluded_indices)
% AENPSK_KNNSEARCH Exact Euclidean k-nearest neighbors without toolboxes.
%
% Inputs use the same row-wise sample layout as MATLAB knnsearch:
%   reference_samples - n_reference x n_features
%   query_samples     - n_query x n_features
%   n_neighbors       - number of returned neighbors
%   excluded_indices  - optional n_query x 1 reference index to exclude
%                       for each query; use NaN when no exclusion is needed.
%
% The distance matrix is evaluated in blocks to avoid allocating the full
% n_query-by-n_reference matrix. Only base MATLAB functions are used.

    if nargin < 4 || isempty(excluded_indices)
        excluded_indices = nan(size(query_samples, 1), 1);
    end
    reference_samples = double(reference_samples);
    query_samples = double(query_samples);
    excluded_indices = double(excluded_indices(:));

    if ~ismatrix(reference_samples) || ~ismatrix(query_samples) || ...
            isempty(reference_samples) || isempty(query_samples)
        error('aenpsk_knnsearch:InvalidInput', ...
            'Reference and query samples must be nonempty matrices.');
    end
    if size(reference_samples, 2) ~= size(query_samples, 2)
        error('aenpsk_knnsearch:FeatureMismatch', ...
            'Reference and query feature counts must match.');
    end
    if numel(excluded_indices) ~= size(query_samples, 1)
        error('aenpsk_knnsearch:ExclusionSizeMismatch', ...
            'excluded_indices must contain one value per query sample.');
    end
    if any(~isfinite(reference_samples), 'all') || ...
            any(~isfinite(query_samples), 'all')
        error('aenpsk_knnsearch:NonfiniteInput', ...
            'Reference and query samples must be finite.');
    end

    n_reference = size(reference_samples, 1);
    n_query = size(query_samples, 1);
    n_neighbors = round(n_neighbors);
    valid_exclusions = isfinite(excluded_indices);
    maximum_neighbors = n_reference - double(any(valid_exclusions));
    if ~isscalar(n_neighbors) || ~isfinite(n_neighbors) || ...
            n_neighbors < 1 || n_neighbors > maximum_neighbors
        error('aenpsk_knnsearch:InvalidNeighborCount', ...
            'Requested neighbor count is outside the available range.');
    end
    if any(valid_exclusions & (excluded_indices < 1 | ...
            excluded_indices > n_reference | ...
            excluded_indices ~= round(excluded_indices)))
        error('aenpsk_knnsearch:InvalidExclusion', ...
            'Excluded reference indices must be valid integers or NaN.');
    end

    neighbor_indices = zeros(n_query, n_neighbors);
    neighbor_distances = zeros(n_query, n_neighbors);
    reference_norms = sum(reference_samples .^ 2, 2).';

    % About 6 MB per distance block for the current 3003-sample FCC data.
    block_size = min(256, n_query);
    for block_start = 1:block_size:n_query
        block_end = min(block_start + block_size - 1, n_query);
        block_indices = block_start:block_end;
        query_block = query_samples(block_indices, :);
        query_norms = sum(query_block .^ 2, 2);
        distance_squared = max(query_norms + reference_norms - ...
            2 * query_block * reference_samples.', 0);

        excluded_block = excluded_indices(block_indices);
        rows_to_exclude = find(isfinite(excluded_block));
        if ~isempty(rows_to_exclude)
            linear_indices = sub2ind(size(distance_squared), ...
                rows_to_exclude, excluded_block(rows_to_exclude));
            distance_squared(linear_indices) = inf;
        end

        [sorted_distance_squared, sorted_indices] = ...
            sort(distance_squared, 2, 'ascend');
        neighbor_indices(block_indices, :) = ...
            sorted_indices(:, 1:n_neighbors);
        neighbor_distances(block_indices, :) = ...
            sqrt(sorted_distance_squared(:, 1:n_neighbors));
    end
end
