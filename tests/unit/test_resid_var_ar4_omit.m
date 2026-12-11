function test_resid_var_ar4_omit
% bvar.priors.resid_var_ar4_omit: bitwise equal to bvar.priors.resid_var_ar4 with nothing omitted;
% with omitted rows, against least squares on the rows that remain; and the error
rng(43, 'twister');
n = 4; T = 60;
Y0 = randn(7, n);
Y = cumsum(randn(T, n));
assert(isequal(bvar.priors.resid_var_ar4_omit(Y0, Y, []), bvar.priors.resid_var_ar4(Y0, Y)), ...
    'resid_var_ar4_omit: differs from resid_var_ar4 with nothing omitted');

omit = [3 20 21 T-2];
s2 = bvar.priors.resid_var_ar4_omit(Y0, Y, omit);
keep = setdiff(1:T, [3:7 20:25 T-2:T]);
for i = 1:n
    [y, Z] = bvar.util.build_lags([Y0(end-3:end, i); Y(:, i)], 4);
    e = y(keep) - Z(keep, :)*(Z(keep, :)\y(keep));
    assert(abs(s2(i)/mean(e.^2) - 1) < 1e-10, ...
        'resid_var_ar4_omit: differs from least squares, variable %d', i);
end

try
    bvar.priors.resid_var_ar4_omit(Y0, Y, 1:T-5);
    error('test_resid_var_ar4_omit:noError', 'omit of all but one row should have errored');
catch err
    assert(strcmp(err.identifier, 'bvar:priors:resid_var_ar4_omit:tooFew'), ...
        'wrong identifier: %s', err.identifier);
end
fprintf('PASS test_resid_var_ar4_omit\n');
end
