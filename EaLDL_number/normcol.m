function Dn = normcol(D)
%NORMCOL Normalize matrix columns to unit ℓ2 norm.
%   Dn = NORMCOL(D) returns D with each column scaled to have unit norm,
%   with a small epsilon for numerical stability.

    norms = sqrt(sum(D.^2, 1));
    norms(norms < 1e-12) = 1;
    Dn = D ./ norms;
end

