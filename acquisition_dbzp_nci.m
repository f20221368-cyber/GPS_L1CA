function acqResults = acquisition_dbzp_nci(longSignal, settings)
% Function performs cold start acquisition using double block zero padding
% with non-coherent integration

%% Initialization ===================================================
% Find number of samples per spreading code
samplesPerCode = round(settings.samplingFreq / ...
    (settings.codeFreqBasis / settings.codeLength));
% Find sampling period
ts = 1 / settings.samplingFreq;

% Number of the frequency bins for the specified search band
numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;

%--- Initialize acqResults ------------------------------------------------
acqResults.carrFreq     = zeros(1, 32);  % Carrier frequencies
acqResults.codePhase    = zeros(1, 32);  % C/A code phases
acqResults.peakMetric   = zeros(1, 32);  % Correlation peak ratios

%--- Input signal power for GLRT statistic calculation --------------------
sigPower = sqrt(var(longSignal(1:samplesPerCode)) * samplesPerCode);

% Perform search for all listed PRN numbers ...
fprintf('(');
for PRN = settings.acqSatelliteList
    %% Generate local signals ========================================
    % Generate C/A code
    caCode = generateCAcode(PRN);
    % Sample the C/A code according to the sampling frequency
    codeValueIndex = floor((ts * (0:samplesPerCode-1)) / ...
        (1/settings.codeFreqBasis));
    caCodeSampled = caCode(rem(codeValueIndex, settings.codeLength) + 1);
    
    % Create double block (2 code periods) with zero padding
    caCodeDoubleBlock = [caCodeSampled zeros(1, samplesPerCode)];
    
    % FFT of the double block local code
    caCodeFreqDom = conj(fft(caCodeDoubleBlock));
    
    %% Double block zero padding acquisition ========================
    results = zeros(numberOfFreqBins, samplesPerCode*2);
    
    for freqBinIndex = 1:numberOfFreqBins
        % Generate carrier frequency for this bin
        carrierFreq = settings.IF + settings.acqSearchBand - ...
            settings.acqSearchStep * (freqBinIndex - 1);
        
        % Generate 2ms of carrier signal
        phasePoints = (0:(2*samplesPerCode-1)) * 2 * pi * ts * carrierFreq;
        sigCarr = exp(-1i * phasePoints);
        
        % Initialize non-coherent integration sum
        nonCohSum = zeros(1, samplesPerCode*2);
        
        for nonCohIndex = 1:settings.acqNonCohTime
            % Take 2ms block of input signal
            signalBlock = longSignal((nonCohIndex-1)*samplesPerCode + 1 : ...
                                   (nonCohIndex+1)*samplesPerCode);
            
            % Remove carrier
            IQ = signalBlock .* sigCarr;
            
            % FFT of the signal block
            IQfreqDom = fft(IQ);
            
            % Circular correlation via frequency domain multiplication
            convCodeIQ = IQfreqDom .* caCodeFreqDom;
            
            % IFFT to get correlation result
            cohResult = abs(ifft(convCodeIQ));
            
            % Non-coherent integration
            nonCohSum = nonCohSum + cohResult;
        end
        
        % Store results for this frequency bin
        results(freqBinIndex, :) = nonCohSum;
    end
    
    %% Find correlation peak ========================================
    [peakRows, peakCols] = find(results == max(results(:)));
    peakSize = results(peakRows(1), peakCols(1));
    
    % Store GLRT statistic
    acqResults.peakMetric(PRN) = peakSize/sigPower/settings.acqNonCohTime;
    
    %% Fine acquisition if peak detected ============================
    if acqResults.peakMetric(PRN) > settings.acqThreshold
        fprintf('%02d ', PRN);
        disp(acqResults.peakMetric(PRN))
        
        % Get coarse frequency estimate
        coarseFreq = settings.IF + settings.acqSearchBand - ...
            settings.acqSearchStep * (peakRows(1) - 1);
        
        % Fine frequency search setup
        fineSearchStep = 25; % Hz
        numOfFineBins = round(settings.acqSearchStep/fineSearchStep) + 1;
        fineFreqBins = coarseFreq + (-settings.acqSearchStep/2:fineSearchStep:settings.acqSearchStep/2);
        
        % Take signal block around detected code phase
        startIdx = max(1, peakCols(1) - samplesPerCode);
        endIdx = min(length(longSignal), peakCols(1) + 3*samplesPerCode - 1);
        sigBlock = longSignal(startIdx:endIdx);
        
        % Perform fine acquisition
        [fineFreq, fineCodePhase] = fineAcquisition(sigBlock, caCodeSampled, ...
            fineFreqBins, samplesPerCode, settings);
        
        % Store results
        acqResults.carrFreq(PRN) = fineFreq;
        acqResults.codePhase(PRN) = fineCodePhase + startIdx - 1;
        
        % Ensure frequency isn't exactly zero
        if acqResults.carrFreq(PRN) == 0
            acqResults.carrFreq(PRN) = 1;
        end
    else
        fprintf('. ');
    end
end

fprintf(')\n');

% Nested function for fine acquisition
function [fineFreq, fineCodePhase] = fineAcquisition(signal, caCode, ...
        freqBins, samplesPerCode, settings)
    % Initialize
    fineResults = zeros(length(freqBins), samplesPerCode);
    ts = 1/settings.samplingFreq;
    
    for fIdx = 1:length(freqBins)
        % Generate carrier for this frequency bin
        phasePoints = (0:length(signal)-1) * 2 * pi * ts * freqBins(fIdx);
        sigCarr = exp(-1i * phasePoints);
        
        % Remove carrier
        baseband = signal .* sigCarr;
        
        % Perform circular correlation with local code
        corrResult = abs(xcorr(baseband, caCode));
        corrResult = corrResult(length(signal):end); % Take valid part
        
        % Store correlation results
        fineResults(fIdx, :) = corrResult(1:samplesPerCode);
    end
    
    % Find peak in fine results
    [maxVal, freqIdx] = max(max(fineResults, [], 2));
    [~, codeIdx] = max(fineResults(freqIdx, :));
    
    fineFreq = freqBins(freqIdx);
    fineCodePhase = codeIdx;
end
end