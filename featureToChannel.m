function H = featureToChannel(feat, Nrx, Nl)
    % channelToFeature 的逆运算
    % feat: [K x L x 2*Nrx*Nl] 实数
    % H:    [K x L x Nrx x Nl] 复数
    [K, L, C] = size(feat);
    half = C / 2;
    if half ~= Nrx * Nl
        error('featureToChannel: dimension mismatch, C=%d, Nrx*Nl=%d', C, Nrx * Nl);
    end
    Hr = reshape(feat(:, :, 1:half),      K, L, Nrx, Nl);
    Hi = reshape(feat(:, :, half+1:end),  K, L, Nrx, Nl);
    H = complex(Hr, Hi);
end
