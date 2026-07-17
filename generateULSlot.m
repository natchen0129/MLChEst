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

    % 构造信道对象（根据 profile 名称自动选择 TDL / CDL 模型）
    channel = buildChannelModel(simParams, waveformInfo.SampleRate, numTx, numRx);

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

function channel = buildChannelModel(simParams, sampleRate, numTx, numRx)
    % 根据 profile 名称前缀自动构造 TDL 或 CDL 信道对象。
    %   'TDL-A' ~ 'TDL-E'  -> nrTDLChannel
    %   'CDL-A' ~ 'CDL-E'  -> nrCDLChannel
    % RandomizeChannel = true 时从 simParams.ChannelProfiles 随机抽取 profile，
    % 并在给定范围内随机化时延扩展与最大多普勒频移；否则使用固定默认值。

    randomize = isfield(simParams, 'RandomizeChannel') && simParams.RandomizeChannel;

    if randomize && isfield(simParams, 'ChannelProfiles') && ~isempty(simParams.ChannelProfiles)
        profiles = simParams.ChannelProfiles;
        profile = profiles{randi(numel(profiles))};
    else
        profile = getFieldOr(simParams, 'DefaultChannelProfile', 'TDL-C');
    end

    if strncmpi(profile, 'CDL', 3)
        % CDL 模型：用单极化线阵映射到期望的收发天线数
        channel = nrCDLChannel;
        channel.DelayProfile = profile;
        channel.TransmitAntennaArray.Size = [numTx 1 1 1 1];
        channel.TransmitAntennaArray.Polarization = 'Co-Polar';
        channel.ReceiveAntennaArray.Size = [numRx 1 1 1 1];
        channel.ReceiveAntennaArray.Polarization = 'Co-Polar';
    else
        % TDL 模型（默认）
        channel = nrTDLChannel;
        channel.DelayProfile = profile;
        channel.NumTransmitAntennas = numTx;
        channel.NumReceiveAntennas = numRx;
    end

    channel.SampleRate = sampleRate;

    if randomize
        dsRange = getFieldOr(simParams, 'DelaySpreadRange', [100e-9 500e-9]);
        channel.DelaySpread = dsRange(1) + rand() * (dsRange(2) - dsRange(1));

        dopRange = getFieldOr(simParams, 'DopplerRange', [5 300]);
        channel.MaximumDopplerShift = dopRange(1) + rand() * (dopRange(2) - dopRange(1));
    else
        channel.DelaySpread = getFieldOr(simParams, 'DefaultDelaySpread', 300e-9);
        channel.MaximumDopplerShift = getFieldOr(simParams, 'DefaultDoppler', 100);
    end
end
