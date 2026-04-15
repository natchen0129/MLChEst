function hMMSE = performMMSEEstimate(hLS, noiseVar)
    [U, S, V] = svd(hLS, 'econ');
    sigma = sqrt(noiseVar);
    Sfilt = S .* (S.^2 ./ (S.^2 + sigma^2));
    hMMSE = U * Sfilt * V';
end
