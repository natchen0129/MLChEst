function hLS = performLSEstimate(rxGrid, dmrsIndices, dmrsSymbols, simParams, carrier)
    % 基于 DM-RS 的初步信道估计 (支持多端口 / MIMO)
    % 输出 hLS: [K x L x Nrx x Nlayers]
    %
    % 说明：使用 nrChannelEstimate 内建的多端口 DM-RS 分离与频时插值。
    % 该函数依赖 5G Toolbox，同时会自动处理 DM-RS Configuration Type 1/2
    % 的 CDM 分组、正交覆盖码等细节，避免手写多端口 LS 时的错位问题。

    if nargin < 5 || isempty(carrier)
        error('performLSEstimate:MissingCarrier', ...
              '需要传入 carrier 配置 (nrCarrierConfig) 以支持多端口 DM-RS。');
    end

    hLS = nrChannelEstimate(carrier, rxGrid, dmrsIndices, dmrsSymbols);
    % hLS: [K x L x Nrx x Nlayers]

    % 可选二维平滑（对每个 (rx, layer) 平面分别应用均值滤波）
    if isfield(simParams, 'EnableLSSmoothing') && simParams.EnableLSSmoothing
        span = simParams.LSSmoothSpan;
        spanF = max(1, round(span(1)));
        spanT = max(1, round(span(2)));
        kernel = ones(spanF, spanT) / (spanF * spanT);

        sz = size(hLS);
        Nrx = 1; Nl = 1;
        if numel(sz) >= 3, Nrx = sz(3); end
        if numel(sz) >= 4, Nl  = sz(4); end

        for r = 1:Nrx
            for l = 1:Nl
                slab = hLS(:, :, r, l);
                slab = complex(conv2(real(slab), kernel, 'same'), ...
                               conv2(imag(slab), kernel, 'same'));
                hLS(:, :, r, l) = slab;
            end
        end
    end
end
