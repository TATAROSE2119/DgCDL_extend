function [B, path_decrease, info] = slssa_pal_optimize( ...
    B_initial, statistics, regularizer, options)
% SLSSA_PAL_OPTIMIZE Parallel augmented-Lagrangian optimizer for SLSSA.
%
% Implements Eqs. (18)-(23).  Rows are updated simultaneously and then
% normalized.  The spectral step alternates the two Barzilai-Borwein rules.

    B = B_initial;
    path_decrease = zeros(size(B));
    stationary_dim = size(B, 1);
    identity = eye(stationary_dim);

    previous_B = [];
    previous_augmented_gradient = [];
    step = 1 / options.eta_initial;
    converged = false;
    relative_change = inf;
    orthogonality_error = norm(B * B.' - identity, 'fro');
    objective_history = nan(options.max_iter, 1);

    for iteration = 1:options.max_iter
        [objective, objective_gradient] = slssa_loss_gradient( ...
            B, statistics, regularizer, options);

        multiplier_argument = objective_gradient * B.';
        multiplier = symmetric_upper_copy(multiplier_argument);
        constraint_target = identity + multiplier / options.beta;
        augmented_gradient = objective_gradient + options.beta ...
            * (B * B.' - constraint_target) * B;

        if ~isempty(previous_B)
            parameter_change = B - previous_B;
            gradient_change = augmented_gradient - previous_augmented_gradient;
            if mod(iteration, 2) == 0
                denominator = sum(parameter_change .* gradient_change, 'all');
                numerator = sum(parameter_change.^2, 'all');
            else
                denominator = sum(gradient_change.^2, 'all');
                numerator = sum(parameter_change .* gradient_change, 'all');
            end
            if denominator > eps && numerator > eps
                step = numerator / denominator;
            else
                step = 1 / options.eta_initial;
            end
            step = min(max(step, options.step_min), options.step_max);
        end

        previous_B = B;
        previous_augmented_gradient = augmented_gradient;

        candidate = B - step * augmented_gradient;
        row_norms = sqrt(sum(candidate.^2, 2));
        row_norms(row_norms < eps) = 1;
        candidate = candidate ./ row_norms;

        if any(~isfinite(candidate), 'all')
            error('slssa_pal_optimize:NonFiniteIterate', ...
                'PAL produced a non-finite iterate. Reduce step_max.');
        end

        delta = candidate - B;
        path_decrease = path_decrease - objective_gradient .* delta;
        B = candidate;

        relative_change = norm(delta, 'fro') / max(1, norm(previous_B, 'fro'));
        orthogonality_error = norm(B * B.' - identity, 'fro');
        objective_history(iteration) = objective;

        if relative_change <= options.tol && ...
                orthogonality_error <= options.orth_tol
            converged = true;
            break;
        end
    end

    % The PAL constraint is BB'=I.  Remove only the residual numerical
    % violation after the iterative solution.
    if orthogonality_error > options.orth_tol
        [left_vectors, ~, right_vectors] = svd(B, 'econ');
        projected_B = left_vectors * right_vectors.';
        [~, final_gradient] = slssa_loss_gradient( ...
            B, statistics, regularizer, options);
        path_decrease = path_decrease - final_gradient .* (projected_B - B);
        B = projected_B;
        orthogonality_error = norm(B * B.' - identity, 'fro');
    end

    info.iterations = iteration;
    info.converged = converged;
    info.relative_change = relative_change;
    info.orthogonality_error = orthogonality_error;
    info.objective_history = objective_history(1:iteration);
    info.final_objective = slssa_loss_gradient( ...
        B, statistics, regularizer, options);
end

function symmetric = symmetric_upper_copy(matrix)
% Psi operator in Eq. (19): copy the upper triangle to the lower triangle.
    upper = triu(matrix);
    symmetric = upper + triu(matrix, 1).';
end
