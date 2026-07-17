function hAI = runAIChannelRefiner(net, hLS, normStats)
    % 使用训练好的 AI 网络对 LS 初估计信道做细化 (支持 MIMO)
    % hLS: [K x L] / [K x L x Nrx] / [K x L x Nrx x Nl] 复数
    % hAI: 与 hLS 同维

    sz = size(hLS);
    Nrx = 1; Nl = 1;
    if numel(sz) >= 3, Nrx = sz(3); end
    if numel(sz) >= 4, Nl  = sz(4); end

    feat = channelToFeature(hLS);   % [K x L x 2*Nrx*Nl]

    if nargin >= 3 && ~isempty(normStats)
        featN = applyNormalize2D(feat, normStats.XMean, normStats.XStd);
        predN = predict(net, featN);
        pred  = applyDenormalize2D(predN, normStats.YMean, normStats.YStd);
    else
        pred = predict(net, feat);
    end

    hAI = featureToChannel(pred, Nrx, Nl);
end
