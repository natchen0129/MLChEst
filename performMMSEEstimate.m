function hMMSE = performMMSEEstimate(hLS, noiseVar)
    % 简化 MMSE 信道估计：对每个 (Rx, Layer) 频时平面独立做 SVD 奇异值维纳滤波。
    % hLS  : [K x L] / [K x L x Nrx] / [K x L x Nrx x Nl]
    % hMMSE: 与 hLS 同维

    hMMSE = hLS;

    sz = size(hLS);
    Nrx = 1; Nl = 1;
    if numel(sz) >= 3, Nrx = sz(3); end
    if numel(sz) >= 4, Nl  = sz(4); end

    for r = 1:Nrx
        for l = 1:Nl
            hMMSE(:, :, r, l) = svdDenoise(hLS(:, :, r, l), noiseVar);
        end
    end
end

function h = svdDenoise(hSlab, noiseVar)
    [U, S, V] = svd(hSlab, 'econ');
    sigma = sqrt(noiseVar);
    Sfilt = S .* (S.^2 ./ (S.^2 + sigma^2));
    h = U * Sfilt * V';
end
