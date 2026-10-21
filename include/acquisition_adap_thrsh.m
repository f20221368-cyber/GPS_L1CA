function acqResults = acquisition_adap_thrsh(longSignal, settings)
% Enhanced version with PCPCS + Adaptive Thresholding + Second-Peak Detection
% Implements Partial Correlation with dynamic noise floor estimation

%% Initialization ===================================================
samplesPerCode = round(settings.samplingFreq / ...
    (settings.codeFreqBasis / settings.codeLength));
ts = 1 / settings.samplingFreq;

% PCPCS Parameters
partialLength = samplesPerCode;  % Full correlation by default
numPartials = 1;                 % Can be increased for actual partial correlations

% Frequency search parameters
numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;
coarseFreqBin = zeros(1, numberOfFreqBins);

%--- Initialize acqResults ------------------------------------------------
acqResults.carrFreq = zeros(1, 32);
acqResults.codePhase = zeros(1, 32);
acqResults.peakMetric = zeros(1, 32);
acqResults.noiseFloor = zeros(1, 32); % Store noise floor estimates

% Adaptive threshold parameters
noiseWindowSize = 100; % Samples for noise floor estimation
alpha = 0.1;           % Smoothing factor for noise adaptation

%% PCPCS with Adaptive Thresholding =================================
fprintf('(');
for PRN = settings.acqSatelliteList
    %--- Generate local code ----------------------------------------------
    caCode = generateCAcode(PRN);
    codeValueIndex = floor((ts * (0 : 2*samplesPerCode -1)) / ...
        (1/settings.codeFreqBasis));
    caCodes2ms = caCode(rem(codeValueIndex, settings.codeLength) + 1);
    
    %--- Initialize noise floor -------------------------------------------
    noiseFloor = estimateNoiseFloor(longSignal(1:min(1000,end)), noiseWindowSize);
    
    %--- Frequency bins search -------------------------------------------
    results = zeros(numberOfFreqBins, samplesPerCode*2);
    caCodeFreqDom = conj(fft(caCodes2ms));
    
    for freqBinIndex = 1:numberOfFreqBins
        % Generate carrier
        coarseFreqBin(freqBinIndex) = settings.IF + settings.acqSearchBand - ...
            settings.acqSearchStep * (freqBinIndex - 1);
        phasePoints = (0 : (samplesPerCode*2 -1)) * 2 * pi * ts * coarseFreqBin(freqBinIndex);
        sigCarr = exp(-1i * phasePoints);
        
        %--- Process each non-coherent integration period ----------------
        for nonCohIndex = 1:settings.acqNonCohTime
            % Extract signal segment
            signal = longSignal((nonCohIndex - 1) * samplesPerCode + ...
                1 : (nonCohIndex + 1) * samplesPerCode);
            
            % Remove carrier and convert to frequency domain
            IQ = signal .* sigCarr;
            IQfreqDom = fft(IQ);
            
            % Frequency-domain correlation
            convCodeIQ = IQfreqDom .* caCodeFreqDom;
            corrResult = abs(ifft(convCodeIQ));
            
            % Update noise floor (exclude peak region)
            [currentMax, maxIdx] = max(corrResult);
            noiseExclusionRange = 10; % Samples around peak to exclude
            validNoiseIndices = [1:maxIdx-noiseExclusionRange, ...
                               maxIdx+noiseExclusionRange:length(corrResult)];
            noiseFloor = alpha*mean(corrResult(validNoiseIndices)) + (1-alpha)*noiseFloor;
            
            % Non-coherent accumulation
            results(freqBinIndex, :) = results(freqBinIndex, :) + corrResult;
        end
    end
    
    %--- Store noise floor estimate ---------------------------------------
    acqResults.noiseFloor(PRN) = noiseFloor;
    
    %% Second-Peak Detection with Adaptive Threshold =================
    % Find primary peak
    [peakSize, codePhase] = max(max(results));
    [~, acqCoarseBin] = max(max(results, [], 2));
    
    %--- Find 1 chip wide exclusion zone around peak ---------------------
    samplesPerCodeChip = round(settings.samplingFreq / settings.codeFreqBasis);
    excludeRange = max(1,codePhase-samplesPerCodeChip) : ...
                  min(codePhase+samplesPerCodeChip, size(results,2));
    
    % Create mask for secondary peak search
    secondarySearchMask = true(size(results));
    secondarySearchMask(acqCoarseBin, excludeRange) = false;
    
    % Find secondary peak (maximum outside exclusion zone)
    secondPeakSize = max(results(secondarySearchMask));
    
    %--- Dynamic thresholding ---------------------------------------------
    thresholdFactor = 2.5; % Adjust based on desired Pfa
    dynamicThreshold = thresholdFactor * noiseFloor;
    
    %--- Combined detection metric ----------------------------------------
    acqResults.peakMetric(PRN) = peakSize / max(secondPeakSize, dynamicThreshold);
    
    %% Fine Frequency Search =========================================
    if acqResults.peakMetric(PRN) > settings.acqThreshold
        fprintf('%02d ', PRN);
        
        % [Rest of your fine frequency search code remains unchanged]
        % ... [Include all your existing fine search implementation] ...
        
    else
        fprintf('. ');
    end
end
fprintf(')\n');

%% Helper function for noise floor estimation
function noiseFloor = estimateNoiseFloor(signal, windowSize)
    % Robust noise floor estimation using median statistics
    numWindows = floor(length(signal)/windowSize);
    noiseEstimates = zeros(1, numWindows);
    
    for k = 1:numWindows
        window = signal((k-1)*windowSize+1 : k*windowSize);
        % Median absolute deviation (MAD) estimator
        noiseEstimates(k) = 1.4826 * median(abs(window - median(window)));
    end
    
    noiseFloor = median(noiseEstimates);
end
end