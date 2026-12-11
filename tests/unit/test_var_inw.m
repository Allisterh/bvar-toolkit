function test_var_inw
% bvar.models.var_inw against the frozen Gibbs loop of guides/gibbs_sampler, draw for draw under
% one seed; with a prior mean and with omitted rows, against the same chain in dense algebra; its
% prior; and the errors
rng(20261211, 'twister');
n = 3; T = 80;
A1 = [.5 .1 0; .1 .4 .1; .2 0 .6];
Sigtrue = .5*eye(n) + .2*ones(n);

%% 1. against the frozen loop of guides/gibbs_sampler, which has two lags; var_inw builds the
% Minnesota variances with bvar.priors.vtheta, which rounds differently from bvar.priors.minn
p = 2; R = 30; burnin = 0;      % no burn-in, so the first draw depends on the starting value
Atrue = [.1*ones(1, n); A1'; zeros(n*(p-1), n)];
Yfull = bvar.util.simulate_var(Atrue, Sigtrue, T + 4);
Y0 = Yfull(1:4, :); Y = Yfull(5:end, :);
[~, Z] = bvar.util.build_lags(Yfull(3:end, :), p);
rng(3, 'twister');
[A_g, Sig_g] = guide_draws(Y0, Y, Z, p, R, burnin);
rng(3, 'twister');
res = bvar.models.var_inw(Y0, Y, p, 'nsim', R, 'burnin', burnin);
dA = res.A - reshape(permute(A_g, [3 1 2]), R, []); dS = res.Sig - permute(Sig_g, [3 1 2]);
assert(max(abs(dA(:))) < 1e-12, 'var_inw: A differs');
assert(max(abs(dS(:))) < 1e-12, 'var_inw: Sig differs');

%% 2. a prior mean of one on the own first lag of the variables lev, against dense algebra
lev = [2 3]; c1 = .1; c2 = .02; c3 = 50; R = 5; burnin = 3;
for p = [1 3 5]
    k = 1 + n*p; q0 = max(p, 4);
    Atrue = [.1*ones(1, n); A1'; zeros(n*(p-1), n)];
    Yfull = bvar.util.simulate_var(Atrue, Sigtrue, T + q0);
    Y0 = Yfull(1:q0, :); Y = Yfull(q0+1:end, :);
    st = rng;
    res = bvar.models.var_inw(Y0, Y, p, 'lev', lev, 'c1', c1, 'c2', c2, 'c3', c3, ...
        'nsim', R, 'burnin', burnin);
    [Ys, Zs] = bvar.util.build_lags(Yfull(q0-p+1:end, :), p);
    [~, V] = bvar.priors.minn(p, c1, c2, c3, Y0, Ys, 4);
    s2 = bvar.priors.resid_var_ar4(Y0, Ys);
    B0 = zeros(k, n); B0(1 + lev(1), lev(1)) = 1; B0(1 + lev(2), lev(2)) = 1;
    assert(isequal(res.s2, s2) && max(abs(res.V(:)./V - 1)) < 1e-15 && isequal(res.B0, B0), ...
        'var_inw: the prior differs, p = %d', p);
    rng(st);
    [A_d, Sig_d] = dense_draws(Ys, Zs, res.V, B0, s2, R, burnin);
    assert(max(abs(res.A(:) - A_d(:))) < 1e-8 && max(abs(res.Sig(:) - Sig_d(:))) < 1e-8, ...
        'var_inw: the draws with a prior mean differ, p = %d', p);
    assert(isequal(size(res.A), [R, k*n]) && isequal(size(res.Sig), [R, n, n]), ...
        'var_inw: the draws have the wrong size, p = %d', p);
end

%% 3. omitted rows, which leave the likelihood together with the p rows after each
p = 2; k = 1 + n*p;
Atrue = [.1*ones(1, n); A1'; zeros(n*(p-1), n)];
Yfull = bvar.util.simulate_var(Atrue, Sigtrue, T + 4);
Y0 = Yfull(1:4, :); Y = Yfull(5:end, :);
rng(5, 'twister'); r1 = bvar.models.var_inw(Y0, Y, p, 'lev', lev, 'nsim', 3, 'burnin', 2);
rng(5, 'twister'); r2 = bvar.models.var_inw(Y0, Y, p, 'lev', lev, 'omit', [], 'nsim', 3, ...
    'burnin', 2);
assert(isequal(r1, r2), 'var_inw: an empty omit changes the result');
omit = [10 11 12 40 T-1];
st = rng;
res = bvar.models.var_inw(Y0, Y, p, 'lev', lev, 'omit', omit, 'nsim', R, 'burnin', burnin);
[Ys, Zs] = bvar.util.build_lags([Y0(end-p+1:end, :); Y], p);
keep = setdiff(1:T, [10:14 40:42 T-1 T]);
B0 = zeros(k, n); B0(1 + lev(1), lev(1)) = 1; B0(1 + lev(2), lev(2)) = 1;
s2 = bvar.priors.resid_var_ar4_omit(Y0, Y, omit);
V = zeros(k, n); V(1, :) = 100;      % the default prior variances, from s2 with omit
for i = 1:n
    for l = 1:p
        for j = 1:n
            if i == j, V(1 + (l-1)*n + j, i) = .2^2/l^2;
            else, V(1 + (l-1)*n + j, i) = .1^2*s2(i)/(l^2*s2(j)); end
        end
    end
end
assert(isequal(res.s2, s2) && max(abs(res.V(:)./V(:) - 1)) < 1e-15, ...
    'var_inw: the prior with omit differs');
rng(st);
[A_d, Sig_d] = dense_draws(Ys(keep, :), Zs(keep, :), res.V, B0, s2, R, burnin);
assert(max(abs(res.A(:) - A_d(:))) < 1e-8 && max(abs(res.Sig(:) - Sig_d(:))) < 1e-8, ...
    'var_inw: the draws with omit differ');

%% 4. the errors
expect_error('bvar:models:var_inw:badData', { ...
    @() bvar.models.var_inw(Y0(:, 1:2), Y, 2), 'Y0 with too few columns';
    @() bvar.models.var_inw(Y0(1:3, :), Y, 2), 'Y0 with too few rows';
    @() bvar.models.var_inw(Y0, [Y; NaN(1, n)], 2), 'NaN in Y'});
expect_error('bvar:models:var_inw:badOption', { ...
    @() bvar.models.var_inw(Y0, Y, 2, 'shrink', 1), 'an unknown option';
    @() bvar.models.var_inw(Y0, Y, 2, 'nsim'), 'an option without a value';
    @() bvar.models.var_inw(Y0, Y, 2, 'lev', 4), 'lev outside the columns';
    @() bvar.models.var_inw(Y0, Y, 2, 'c1', 0), 'c1 = 0';
    @() bvar.models.var_inw(Y0, Y, 2, 'c2', -1), 'c2 < 0';
    @() bvar.models.var_inw(Y0, Y, 2, 'c3', []), 'an empty c3';
    @() bvar.models.var_inw(Y0, Y, 2, 'nsim', 0), 'nsim = 0';
    @() bvar.models.var_inw(Y0, Y, 2, 'burnin', 2.5), 'a fractional burnin';
    @() bvar.models.var_inw(Y0, Y, 2, 'omit', T + 1), 'omit outside the rows';
    @() bvar.models.var_inw(Y0, Y, 2, 'omit', 1:T), 'omit of every row';
    @() bvar.models.var_inw(Y0, Y, 2, 'omit', 1:5:T), 'omit leaving no rows'});
fprintf('PASS test_var_inw\n');
end

function [store_A, store_Sig] = guide_draws(Y0, Y, Z, p, nsim, burnin)
% frozen from sections 1 and 2 of guides/gibbs_sampler/guide.m at 479b50d, with nsim and burnin
% set by the caller
[T, n] = size(Y); k = size(Z, 2);
[~, V, s2] = bvar.priors.minn(p, .2^2, .1^2, 10^2, Y0, Y, 4);
nu0 = n + 2; S0 = diag(s2);        % Sig ~ IW(nu0, S0), with prior mean S0
iV = spdiags(1./V, 0, k*n, k*n);   % beta ~ N(0, V), the Minnesota variances
Sig = S0;                          % the starting value
store_A = zeros(k, n, nsim); store_Sig = zeros(n, n, nsim);
for isim = 1:burnin + nsim
    A = bvar.samplers.var_coef_joint(Y, Z, Sig, ones(T, 1), iV);   % beta given Sig
    U = Y - Z*A;
    Sig = iwishrnd(S0 + U'*U, nu0 + T);                            % Sig given beta
    if isim > burnin
        store_A(:, :, isim - burnin) = A;
        store_Sig(:, :, isim - burnin) = Sig;
    end
end
end

function [A, Sig] = dense_draws(Y, Z, V, B0, s2, nsim, burnin)
% the same chain in dense algebra, with the prior mean B0 in the posterior mean of vec(A)
[T, n] = size(Y); k = size(Z, 2);
iV = diag(1./V(:)); S0 = diag(s2); Sigr = S0;
A = zeros(nsim, k*n); Sig = zeros(nsim, n, n);
for isim = 1:burnin + nsim
    iSig = inv(Sigr); iSig = (iSig + iSig')/2;
    K = iV + kron(iSig, Z'*Z);
    C = chol(K, 'lower');
    c = iV*B0(:) + reshape(Z'*Y*iSig, k*n, 1);
    Ar = reshape(C'\(C\c + randn(k*n, 1)), k, n);
    U = Y - Z*Ar;
    Sigr = iwishrnd(S0 + U'*U, n + 2 + T);
    if isim > burnin
        A(isim - burnin, :) = Ar(:)';
        Sig(isim - burnin, :, :) = Sigr;
    end
end
end

function expect_error(id, cases)
% each call in the first column of cases must raise the error id
for ib = 1:size(cases, 1)
    try
        cases{ib, 1}();
        error('test_var_inw:noError', '%s should have errored', cases{ib, 2});
    catch err
        assert(strcmp(err.identifier, id), 'wrong identifier for %s: %s', cases{ib, 2}, ...
            err.identifier);
    end
end
end
