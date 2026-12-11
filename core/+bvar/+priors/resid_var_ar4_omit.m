% bvar.priors.resid_var_ar4_omit - residual variances of univariate AR(4) models, as
% bvar.priors.resid_var_ar4, leaving out each row whose value or any of whose four lags is an
% omitted row. Written for this toolkit.
%
%   sig2 = bvar.priors.resid_var_ar4_omit(Y0, Y, omit)
%
%   Y0   : presample rows; the last 4 are prepended to Y
%   Y    : T x n estimation sample
%   omit : indices of rows of Y to leave out, such as the quarters of the pandemic; the fits drop
%          rows omit, omit + 1, ..., omit + 4 and need at least 5 of the others
%   sig2 : n-vector of AR(4) residual variances, equal to bvar.priors.resid_var_ar4(Y0, Y) when
%          omit is empty

function sig2 = resid_var_ar4_omit(Y0, Y, omit)
[T, n] = size(Y);
drop = omit(:) + (0:4);
keep = true(T, 1); keep(drop(drop <= T)) = false;
if sum(keep) < 5
    error('bvar:priors:resid_var_ar4_omit:tooFew', ...
        'the AR(4) fits keep %d rows and need at least 5', sum(keep));
end
sig2 = zeros(n, 1);
tmpY = [Y0(end-4+1:end, :); Y];
for i = 1:n
    Z = [ones(T,1) tmpY(4:end-1,i) tmpY(3:end-2,i) tmpY(2:end-3,i) tmpY(1:end-4,i)];
    y = tmpY(5:end, i);
    Z = Z(keep, :); y = y(keep);
    tmpb = (Z'*Z)\(Z'*y);
    sig2(i) = mean((y-Z*tmpb).^2);
end
end
