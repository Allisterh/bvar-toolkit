% bvar.models.var_inw - posterior draws of a VAR under the independent normal and inverse-Wishart
% prior, by Gibbs sampling. Written for this toolkit.
%
%   res = bvar.models.var_inw(Y0, Y, p)
%   res = bvar.models.var_inw(Y0, Y, p, 'lev', [3 4], 'c1', .2^2, 'c2', .1^2, 'nsim', 20000)
%
%   Y0 : presample, at least max(p, 4) rows, same columns as Y
%   Y  : T x n sample
%   p  : lag length
%
%   'lev'    : the variables in levels, whose own first lag has prior mean one; default none
%   'c1'     : shrinkage of the own lags, default .2^2
%   'c2'     : shrinkage of the lags of the other variables, default .1^2
%   'c3'     : prior variance of the intercepts, default 100
%   'nsim'   : number of draws kept, default 10000
%   'burnin' : number of draws discarded first, default 1000
%   'omit'   : indices of rows of Y that play no part in estimation, such as the quarters of the
%              pandemic; the likelihood drops each row whose value or any of whose p lags is an
%              omitted row, and the AR(4) fits for s2 drop the same with four lags; default none
%
%   res.s2  : n x 1 residual variances of AR(4) fits (bvar.priors.resid_var_ar4_omit)
%   res.V, res.B0 : k x n prior variances and prior means of the coefficients on
%             x_t = (1, y_{t-1}', ..., y_{t-p}')', k = 1 + n*p, one column per equation
%   res.A   : nsim x k*n coefficients, each row a k x n matrix A(:)'
%   res.Sig : nsim x n x n error covariance matrices
%
% The prior is vec(A) ~ N(vec(B0), diag(V(:))), independent of Sig ~ IW(n + 2, diag(s2)). V is
% the Minnesota prior of bvar.priors.minn, built from s2 by bvar.priors.minnesota_C and
% bvar.priors.vtheta: c3 for the intercepts, c1/l^2 for lag l of the own variable and
% c2*s2(i)/(l^2*s2(j)) for lag l of variable j in equation i. The sampler starts at
% Sig = diag(s2) and alternates A given Sig (bvar.samplers.var_coef_joint) and Sig given A. Each
% sweep consumes k*n standard normals and one call to iwishrnd. The draws are serially
% dependent, so check them with bvar.diag before use. res.A and res.Sig have the layout of
% bvar.forecast.predictive.
%
% See:
% Chan, J.C.C. (2027). Bayesian Macroeconometrics: Methods and Applications. Chapman &
% Hall/CRC.

function res = var_inw(Y0, Y, p, varargin)
lev = []; c1 = .2^2; c2 = .1^2; c3 = 100; nsim = 10000; burnin = 1000; omit = [];
iv = 1;
while iv <= numel(varargin)
    if iv == numel(varargin)
        error('bvar:models:var_inw:badOption', 'option ''%s'' has no value', ...
            char(string(varargin{iv})));
    end
    switch lower(char(string(varargin{iv})))
        case 'lev',    lev = varargin{iv+1};
        case 'c1',     c1 = varargin{iv+1};
        case 'c2',     c2 = varargin{iv+1};
        case 'c3',     c3 = varargin{iv+1};
        case 'nsim',   nsim = varargin{iv+1};
        case 'burnin', burnin = varargin{iv+1};
        case 'omit',   omit = varargin{iv+1};
        otherwise, error('bvar:models:var_inw:badOption', 'unknown option ''%s''', ...
                char(string(varargin{iv})));
    end
    iv = iv + 2;
end

[T, n] = size(Y);
if size(Y0, 2) ~= n
    error('bvar:models:var_inw:badData', 'Y0 has %d columns and Y has %d', size(Y0, 2), n);
end
if size(Y0, 1) < max(p, 4)
    error('bvar:models:var_inw:badData', ...
        'Y0 has %d rows; the lags and the AR(4) fits need at least %d', size(Y0, 1), max(p, 4));
end
if ~all(isfinite([Y0(:); Y(:)]))
    error('bvar:models:var_inw:badData', 'Y0 and Y contain NaN or Inf');
end
ispos = @(x) isscalar(x) && isnumeric(x) && x > 0;
iscount = @(x, lo) isscalar(x) && isnumeric(x) && x >= lo && x == fix(x);
if ~all(ismember(lev, 1:n)) || ~ispos(c1) || ~ispos(c2) || ~ispos(c3) || ~iscount(nsim, 1) ...
        || ~iscount(burnin, 0)
    error('bvar:models:var_inw:badOption', ['lev must index columns of Y, c1, c2 and c3 must ' ...
        'be positive, nsim a positive integer and burnin a nonnegative integer']);
end
if ~(isnumeric(omit) && all(ismember(omit(:), 1:T)))
    error('bvar:models:var_inw:badOption', 'omit must index rows of Y');
end
drop = unique(omit(:) + (0:max(p, 4)));
if T - nnz(drop <= T) < 5
    error('bvar:models:var_inw:badOption', ['omit and the %d rows after each leave %d rows of ' ...
        'Y; the likelihood and the AR(4) fits need at least 5'], max(p, 4), T - nnz(drop <= T));
end
drop = omit(:) + (0:p);
keep = true(T, 1); keep(drop(drop <= T)) = false;

[~, Z] = bvar.util.build_lags([Y0(end-p+1:end, :); Y], p);
k = size(Z, 2);
s2 = bvar.priors.resid_var_ar4_omit(Y0, Y, omit);
[C, i1, i2] = bvar.priors.minnesota_C(n, p, s2);
[~, V] = bvar.priors.vtheta(i1, i2, [c1 c2 NaN c3], C, s2);
V(1:k:end) = c3;                  % the intercepts of bvar.priors.minn; vtheta gives c3*s2
B0 = zeros(k, n);
B0(sub2ind(size(B0), 1 + lev, lev)) = 1;
Y = Y(keep, :); Z = Z(keep, :); T = size(Y, 1);

nu0 = n + 2; S0 = diag(s2);
iV = spdiags(1./V, 0, k*n, k*n);
D = Y - Z*B0;                     % A - B0 has prior mean zero, as var_coef_joint requires
Sigr = S0;
A = zeros(nsim, k*n); Sig = zeros(nsim, n, n);
for isim = 1:burnin + nsim
    Ar = B0 + bvar.samplers.var_coef_joint(D, Z, Sigr, ones(T, 1), iV);   % A given Sig
    U = Y - Z*Ar;
    Sigr = iwishrnd(S0 + U'*U, nu0 + T);                                   % Sig given A
    if isim > burnin
        A(isim - burnin, :) = Ar(:)';
        Sig(isim - burnin, :, :) = Sigr;
    end
end
res = struct('s2', s2, 'V', reshape(V, k, n), 'B0', B0, 'A', A, 'Sig', Sig);
end
