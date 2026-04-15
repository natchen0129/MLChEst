%% ========== LS 信道估计 (作为 AI 输入) ==========
function lsEstimate = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams)
    % 提取接收到的 DM-RS
    rxDMRS = rxGrid(dmrsIndices);

    % LS 估计: H_est = Y/X
    hLS = rxDMRS ./ dmrsSymbols;

    % 将 DM-RS 位置的估计映射到整个网格
    [H, W] = size(rxGrid);
    lsEstimate = nan(H, W);

    % 获取 DM-RS 位置
    [dmrsSubcarriers, dmrsSymbolsIdx] = ind2sub([H W], dmrsIndices);

    % 1) 频域插值: 在包含 DM-RS 的符号上，对子载波做插值
    usedSymbols = unique(dmrsSymbolsIdx(:)).';
    for sym = usedSymbols
        idx = (dmrsSymbolsIdx == sym);
        sc = dmrsSubcarriers(idx);
        h = hLS(idx);

        [scUnique, ia] = unique(sc);
        hUnique = h(ia);

        if numel(scUnique) >= 3
            lsEstimate(:, sym) = interp1(scUnique, hUnique, (1:H).', 'pchip', 'extrap');
        elseif numel(scUnique) == 2
            lsEstimate(:, sym) = interp1(scUnique, hUnique, (1:H).', 'linear', 'extrap');
        elseif numel(scUnique) == 1
            lsEstimate(:, sym) = repmat(hUnique, H, 1);
        end
    end

    % 2) 时域插值: 沿 OFDM 符号方向补全
    for sc = 1:H
        row = lsEstimate(sc, :);
        known = find(~isnan(row));
        if numel(known) >= 3
            lsEstimate(sc, :) = interp1(known, row(known), 1:W, 'pchip', 'extrap');
        elseif numel(known) == 2
            lsEstimate(sc, :) = interp1(known, row(known), 1:W, 'linear', 'extrap');
        elseif numel(known) == 1
            lsEstimate(sc, :) = row(known);
        else
            lsEstimate(sc, :) = 0;
        end
    end

    % 3) 可选二维平滑：抑制高噪声场景下 LS 估计离群点
    if nargin >= 4 && isfield(simParams, 'EnableLSSmoothing') && simParams.EnableLSSmoothing
        span = simParams.LSSmoothSpan;
        spanF = max(1, round(span(1)));
        spanT = max(1, round(span(2)));
        kernel = ones(spanF, spanT) / (spanF * spanT);
        lsEstimate = complex( ...
            conv2(real(lsEstimate), kernel, 'same'), ...
            conv2(imag(lsEstimate), kernel, 'same'));
    end
end
