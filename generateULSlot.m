function [rxGrid, noiseVar, txBits, dataIndices, dmrsIndices, dmrsSymbols, trueChannel] = generateULSlot(simParams, dmrsConfig, snrDB)
    carrier = nrCarrierConfig;
    carrier.NSizeGrid = simParams.NRB;
    carrier.SubcarrierSpacing = simParams.SCS;
    carrier.NSlot = 0;
    carrier.NFrame = 0;

    pusch = nrPUSCHConfig;
    pusch.Modulation = simParams.Modulation;
    pusch.NumLayers = simParams.NumLayers;
    pusch.PRBSet = 0:simParams.NRB-1;

    pusch.DMRS.DMRSConfigurationType = dmrsConfig.DMRSConfigurationType;
    pusch.DMRS.DMRSTypeAPosition = dmrsConfig.DMRSTypeAPosition;
    pusch.DMRS.DMRSAdditionalPosition = dmrsConfig.DMRSAdditionalPosition;

    dataIndices = nrPUSCHIndices(carrier, pusch);
    [~, puschInfo] = nrPUSCHIndices(carrier, pusch);
    txBits = randi([0 1], puschInfo.G, 1);

    txDataSymbols = nrPUSCH(carrier, pusch, txBits);
    txGrid = nrResourceGrid(carrier, simParams.NumLayers);
    txGrid(dataIndices) = txDataSymbols;

    dmrsSymbols = nrPUSCHDMRS(carrier, pusch);
    dmrsIndices = nrPUSCHDMRSIndices(carrier, pusch);
    txGrid(dmrsIndices) = dmrsSymbols;

    [txWaveform, waveformInfo] = nrOFDMModulate(carrier, txGrid);

    channel = nrTDLChannel;
    channel.NumTransmitAntennas = 1;
    channel.NumReceiveAntennas = 1;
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

    pathFilters = getPathFilters(channel);
    Hperfect = nrPerfectChannelEstimate(carrier, pathGains, pathFilters, 0, sampleTimes);
    trueChannel = squeeze(Hperfect(:, :, 1, 1));

    signalPower = mean(abs(rxWaveform).^2);
    noiseVar = signalPower / (10^(snrDB/10));
    noise = sqrt(noiseVar/2) * (randn(size(rxWaveform)) + 1j*randn(size(rxWaveform)));
    rxWaveform = rxWaveform + noise;

    rxGrid = nrOFDMDemodulate(carrier, rxWaveform);

    [hGrid, wGrid] = size(rxGrid);
    trueChannel = trueChannel(1:hGrid, 1:wGrid);
end