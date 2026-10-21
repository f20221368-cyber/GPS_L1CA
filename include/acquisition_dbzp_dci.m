function acqResults = acquisition_dbzp_dci(longSignal, settings)
%Function performs cold start acquisition using DBZP+DCI method
%(Double-Block Zero-Padding + Differential Coherent Integration)
%Updated for weak signal acquisition (3-6dB better than standard PCPS)
%Now using peak ratio metric (first peak/second peak) for detection

%% Initialization ===================================================
% Find number of samples per spreading code
samplesPerCode = round(settings.samplingFreq / ...
    (settings.codeFreqBasis / settings.codeLength));
ts = 1 / settings.samplingFreq;

% DBZP Parameters
blockSize = samplesPerCode;          % Size of each processing block
zeroPaddingSize = samplesPerCode;    % Zero-padding size
totalLength = blockSize + zeroPaddingSize; % FFT length for DBZP

% Frequency search parameters
numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;
coarseFreqBin = zeros(1, numberOfFreqBins);

%--- Initialize acqResults ------------------------------------------------
acqResults.carrFreq = zeros(1, 32);
acqResults.codePhase = zeros(1, 32);
acqResults.peakMetric = zeros(1, 32);

%% DBZP + DCI Acquisition Core ======================================
fprintf('(');
for PRN = settings.acqSatelliteList
    %--- Generate local code with zero-padding for DBZP -------------------
    caCodeTable = makeCaTable(PRN, settings);
    caCodePadded = [caCodeTable, zeros(1, zeroPaddingSize)];
    caCodeFreqDom = conj(fft(caCodePadded));
    
    %--- Determine number of blocks to process ---------------------------
    numBlocks = floor(length(longSignal) / blockSize) - 1; % Overlapping blocks
    minBlocksForDCI = 5;  % Minimum blocks for effective DCI
    
    %--- Initialize correlation matrices ---------------------------------
    dciResults = zeros(numberOfFreqBins, totalLength);
    prevCohResult = zeros(numberOfFreqBins, totalLength);
    
    %--- Frequency bins search -------------------------------------------
    for freqBinIndex = 1:numberOfFreqBins
        % Generate carrier frequency for this bin
        coarseFreqBin(freqBinIndex) = settings.IF + settings.acqSearchBand - ...
            settings.acqSearchStep * (freqBinIndex - 1);
        
        % Phase points for carrier generation
        phasePoints = (0 : totalLength-1) * 2 * pi * ts * coarseFreqBin(freqBinIndex);
        
        %--- Process each block with DBZP ---------------------------------
        for blockIdx = 1:numBlocks
            % Extract and zero-pad signal block
            startIdx = (blockIdx-1)*blockSize + 1;
            endIdx = startIdx + blockSize - 1;
            signalBlock = longSignal(startIdx:endIdx);
            signalBlockPadded = [signalBlock, zeros(1, zeroPaddingSize)];
            
            % Generate carrier and remove from signal
            sigCarr = exp(-1i * phasePoints);
            IQ = signalBlockPadded .* sigCarr;
            
            % Frequency-domain correlation (DBZP core)
            IQfreqDom = fft(IQ);
            convCodeIQ = IQfreqDom .* caCodeFreqDom;
            cohResult = ifft(convCodeIQ);
            
            %--- Differential Coherent Integration -----------------------
            if blockIdx >= minBlocksForDCI
                dciResults(freqBinIndex, :) = dciResults(freqBinIndex, :) + ...
                    (cohResult .* conj(prevCohResult(freqBinIndex, :)));
            end
            prevCohResult(freqBinIndex, :) = cohResult;
        end
    end
    
    %--- Find correlation peaks ------------------------------------------
    absResults = abs(dciResults);
    [peakValue, acqCoarseBin] = max(max(absResults, [], 2));
    [~, codePhase] = max(max(absResults));
    
    %--- Find the second highest peak ------------------------------------
    % Find 1 chip wide C/A code phase exclude range around the peak
    samplesPerCodeChip = round(settings.samplingFreq / settings.codeFreqBasis);
    excludeRangeIndex1 = codePhase - samplesPerCodeChip;
    excludeRangeIndex2 = codePhase + samplesPerCodeChip;
    
    % Correct exclude range if it includes array boundaries
    if excludeRangeIndex1 < 2
        codePhaseRange = excludeRangeIndex2 : ...
                         (totalLength + excludeRangeIndex1);
    elseif excludeRangeIndex2 >= totalLength
        codePhaseRange = (excludeRangeIndex2 - totalLength) : ...
                         excludeRangeIndex1;
    else
        codePhaseRange = [1:excludeRangeIndex1, ...
                          excludeRangeIndex2 : totalLength];
    end
    
    % Find the second highest correlation peak in the same frequency bin
    secondPeakSize = max(absResults(acqCoarseBin, codePhaseRange));
    
    %--- Calculate peak ratio metric -------------------------------------
    acqResults.peakMetric(PRN) = peakValue / secondPeakSize;
    
    %% Fine Frequency Search =========================================
    if acqResults.peakMetric(PRN) > settings.acqThreshold
        fprintf('%02d ', PRN);
        disp(acqResults.peakMetric(PRN))
        
        %--- Fine search parameters ---------------------------------------
        fineSearchStep = 25; % Hz
        numOfFineBins = round(settings.acqSearchStep/fineSearchStep) + 1;
        fineFreqBins = zeros(1, numOfFineBins);
        fineResult = zeros(1, numOfFineBins);
        
        %--- Prepare extended signal for fine search ----------------------
        fineSignalLength = 20*samplesPerCode; % 20ms for bit transition handling
        if (codePhase + fineSignalLength -1) > length(longSignal)
            fineSignalLength = length(longSignal) - codePhase;
        end
        fineSignal = longSignal(codePhase : codePhase + fineSignalLength -1);
        
        %--- Generate local code for fine search --------------------------
        caCode = generateCAcode(PRN);
        codeValueIndex = floor((ts * (0:fineSignalLength-1)) / ...
            (1/settings.codeFreqBasis));
        caCodeFine = caCode(rem(codeValueIndex, settings.codeLength) + 1);
        
        %--- Fine frequency bins search ----------------------------------
        for fineBinIndex = 1:numOfFineBins
            fineFreq = coarseFreqBin(acqCoarseBin) + ...
                settings.acqSearchStep/2 - fineSearchStep*(fineBinIndex-1);
            fineFreqBins(fineBinIndex) = fineFreq;
            
            % Generate carrier
            finePhasePoints = (0:fineSignalLength-1) * 2 * pi * ts * fineFreq;
            sigCarrFine = exp(-1i * finePhasePoints);
            
            % Correlate
            basebandSig = fineSignal .* caCodeFine .* sigCarrFine;
            
            % Handle possible bit transitions (20ms)
            maxPower = 0;
            for comIndex = 1:20
                if (comIndex + 19)*samplesPerCode <= fineSignalLength
                    comPower = abs(sum(basebandSig((comIndex-1)*samplesPerCode +1 : ...
                        (comIndex+19)*samplesPerCode)));
                    maxPower = max(maxPower, comPower);
                end
            end
            fineResult(fineBinIndex) = maxPower;
        end
        
        %--- Store fine acquisition results -------------------------------
        [~, maxFinBin] = max(fineResult);
        acqResults.carrFreq(PRN) = fineFreqBins(maxFinBin);
        acqResults.codePhase(PRN) = codePhase;
        
        % Handle zero frequency case
        if acqResults.carrFreq(PRN) == 0
            acqResults.carrFreq(PRN) = 1;
        end
        
    else
        %--- No signal detected ------------------------------------------
        fprintf('. ');
    end
end
fprintf(')\n');