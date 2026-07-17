function [rxGrid, noiseVar, txBits, dataIndices, dmrsIndices, dmrsSymbols, trueChannel] = generateULSlot(simParams, dmrsConfig, snrDB)
    % 生成一个 NR PUSCH 上行时隙（支持 SISO/SIMO/MIMO）
    % 输出：
    %   rxGrid       : [K x L x Nrx]        接收端 OFDM 网格
    %   noiseVar     : 标量                  频域 per-RE 噪声方差（近似）
    %   txBits       : [G x 1]               发端比特
    %   dataIndices  : [Ndata x NumLayers]   数据 RE 线性索引（按层）
    %   dmrsIndices  : [Ndmrs x NumLayers]   DM-RS RE 线性索引（按层）
    %   dmrsSymbols  : [Ndmrs x NumLayers]   DM-RS 参考符号
    %   trueChannel  : [K x L x Nrx x NumLayers] 理想信道响应（AI 监督标签）

    carrier = nrCarrierConfig;
    carrier.NSizeGrid = simParams.NRB;
    carrier.SubcarrierSpacing = simParams.SCS;
    carrier.NSlot = 0;
    carrier.NFrame = 0;

    numLayers = getFieldOr(simParams, 'NumLayers', 2);
    numTx = getFieldOr(simParams, 'NumTxAntennas', numLayers);
    numRx = getFieldOr(simParams, 'NumRxAntennas', 2);

    pusch = nrPUSCHConfig;
    pusch.Modulation = simParams.Modulation;
    pusch.NumLayers = numLayers;
    pusch.PRBSet = 0:simParams.NRB-1;
    pusch.TransmissionScheme = 'nonCodebook';   % layer i -> antenna port i

    pusch.DMRS.DMRSConfigurationType = dmrsConfig.DMRSConfigurationType;
    pusch.DMRS.DMRSTypeAPosition = dmrsConfig.DMRSTypeAPosition;
    pusch.DMRS.DMRSAdditionalPosition = dmrsConfig.DMRSAdditionalPosition;

    [dataIndices, puschInfo] = nrPUSCHIndices(carrier, pusch);
    txBits = randi([0 1], puschInfo.G, 1);

    txDataSymbols = nrPUSCH(carrier, pusch, txBits);
    txGrid = nrResourceGrid(carrier, numLayers);
    txGrid(dataIndices) = txDataSymbols;

    dmrsSymbols = nrPUSCHDMRS(carrier, pusch);
    dmrsIndices = nrPUSCHDMRSIndices(carrier, pusch);
    txGrid(dmrsIndices) = dmrsSymbols;

    [txWaveform, waveformInfo] = nrOFDMModulate(carrier, txGrid);
    % txWaveform: [Nsamp x NumLayers], nonCodebook 下等价于 [Nsamp x Ntx]

    channel = nrTDLChannel;
    channel.NumTransmitAntennas = numTx;
    channel.NumReceiveAntennas = numRx;
    channel.SampleRate = waveformInfo.SampleRate;

    if isfield(simParams, 'RandomizeChannel') && simParams.RandomizeChannel
        profiles = simParams.ChannelProfiles;
        channel.DelayProfile = profiles{randi(numel(profiles))};

        dsRange = simParams.DelaySpreadRange;
        channel.DelaySpread = dsRange(1) + rand() * (dsRange(2) - dsRange(1));

        dopRange = simParams.DopplerRange;
        channel.MaximumDopplerShift = dopRange(1) + rand() * (dopRange(2) - dopRange(1));
    else
        channel.DelayProfile = 'TDL-C';
        channel.DelaySpread = 300e-9;
        channel.MaximumDopplerShift = 100;
    end

    [rxWaveform, pathGains, sampleTimes] = channel(txWaveform);
    % rxWaveform: [Nsamp x Nrx]

    pathFilters = getPathFilters(channel);
    Hperfect = nrPerfectChannelEstimate(carrier, pathGains, pathFilters, 0, sampleTimes);
    % Hperfect: [K x L x Nrx x Ntx]

    % 加噪（在时域按整体平均功率算 SNR）
    signalPower = mean(abs(rxWaveform).^2, 'all');
    noiseVar = signalPower / (10^(snrDB/10));
    noise = sqrt(noiseVar/2) * (randn(size(rxWaveform)) + 1j*randn(size(rxWaveform)));
    rxWaveform = rxWaveform + noise;

    rxGrid = nrOFDMDemodulate(carrier, rxWaveform);
    % rxGrid: [K x L x Nrx]

    [K, L, ~] = size(rxGrid);
    % nonCodebook 下 layer == 物理天线端口，Nlayers == Ntx
    trueChannel = Hperfect(1:K, 1:L, 1:numRx, 1:numLayers);
end

function v = getFieldOr(s, name, default)
    if isfield(s, name) && ~isempty(s.(name))
        v = s.(name);
    else
        v = default;
    end
end
