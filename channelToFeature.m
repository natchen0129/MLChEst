function feat = channelToFeature(H)
    % 将复数信道张量转换为神经网络实数特征。
    % H:    [K x L]           或
    %       [K x L x Nrx]     或
    %       [K x L x Nrx x Nl] 复数
    % feat: [K x L x 2*Nrx*Nl] 实数（前半为所有实部通道，后半为所有虚部通道）

    sz = size(H);
    K = sz(1);
    L = sz(2);
    if numel(sz) >= 4
        Nrx = sz(3);
        Nl = sz(4);
    elseif numel(sz) == 3
        Nrx = sz(3);
        Nl = 1;
    else
        Nrx = 1;
        Nl = 1;
    end

    H = reshape(H, K, L, Nrx, Nl);
    Hr = reshape(real(H), K, L, Nrx * Nl);
    Hi = reshape(imag(H), K, L, Nrx * Nl);
    feat = cat(3, Hr, Hi);
end
