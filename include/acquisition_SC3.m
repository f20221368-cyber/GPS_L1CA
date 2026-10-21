
%-===========================================================================================================================

function acqResults = acquisition_CDR_CNS(longSignal, settings)
% Enhanced GPS L1 C/A acquisition with CDR and CNS for weak signals
% Handles complex signals properly with both coarse and fine acquisition

% Apply Cognitive Noise Suppression (CNS) to real and imaginary parts separately
if isfield(settings, 'noiseSuppressionEnable') && settings.noiseSuppressionEnable
    longSignal = complex(cognitiveNoiseSuppression(real(longSignal)), ...
                        cognitiveNoiseSuppression(imag(longSignal)));

end

% Condition input signal to speed up acquisition
if isfield(settings, 'resamplingThreshold') && isfield(settings, 'resamplingflag')
    if (settings.samplingFreq > settings.resamplingThreshold && settings.resamplingflag == 1)
        longSignal = resampleSignal(longSignal, settings);
    end
end

% Initialization
samplesPerCode = round(settings.samplingFreq / (settings.codeFreqBasis / settings.codeLength));
ts = 1 / settings.samplingFreq;
phasePoints = (0 : (samplesPerCode * 2 -1)) * 2 * pi * ts;
numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;

% Variables for fine acquisition
fineSearchStep = 25; % Hz
numOfFineBins = round(settings.acqSearchStep/fineSearchStep) + 1;
finePhasePoints = (0 : (40*samplesPerCode-1)) * 2 * pi * ts;
sumPerCode = zeros(1,40);

% Initialize acqResults
acqResults = struct();
acqResults.carrFreq = zeros(1, 32);
acqResults.codePhase = zeros(1, 32);
acqResults.peakMetric = zeros(1, 32);

fprintf('(');
for PRN = settings.acqSatelliteList
    % Generate local C/A codes
    caCodesTable = makeCaTable(PRN, settings);
    caCodes2ms = [caCodesTable zeros(1, samplesPerCode)];
    caCodeFreqDom = conj(fft(caCodes2ms));

    % Perform Compressive Doppler Recovery (CDR) for frequency search
    freqBins = compressiveDopplerRecovery(longSignal, settings);

    results = zeros(length(freqBins), samplesPerCode * 2);
    for fIdx = 1:length(freqBins)
        sigCarr = exp(-1i * freqBins(fIdx) * phasePoints);
        for nonCohIndex = 1:settings.acqNonCohTime
            startIdx = (nonCohIndex - 1) * samplesPerCode + 1;
            endIdx = (nonCohIndex + 1) * samplesPerCode;
            if endIdx > length(longSignal)
                break;
            end
            signalSegment = longSignal(startIdx:endIdx);
            IQ = signalSegment .* sigCarr;
            IQfreqDom = fft(IQ);
            convCodeIQ = IQfreqDom .* caCodeFreqDom;
            cohResult = abs(ifft(convCodeIQ));
            results(fIdx, :) = results(fIdx, :) + cohResult;
        end
    end

    % Find correlation peak
    [maxRows, codePhases] = max(results, [], 2);
    [peakSize, freqBin] = max(maxRows);
    codePhase = codePhases(freqBin);

    % Calculate peak metric
    noiseVar = var(longSignal(1:samplesPerCode));
    ab = peakSize / sqrt(noiseVar * samplesPerCode);
    acqResults.peakMetric(PRN)=ab/(settings.acqNonCohTime *2.3);

    % Detection decision
    if acqResults.peakMetric(PRN) > settings.acqThreshold
        fprintf('%02d ', PRN);
        disp(acqResults.peakMetric(PRN))

        %% Fine acquisition ===========================================
        % Generate 40ms C/A code
        caCode40ms = repmat(caCodesTable, 1, 40);

        % Take 40ms of signal starting at the detected code phase
        sig40cm = longSignal(codePhase:codePhase + 40*samplesPerCode -1);

        % Initialize fine acquisition variables
        fineFreqBins = zeros(1, numOfFineBins);
        fineResult = zeros(1, numOfFineBins);

        % Perform fine frequency search
        for fineBinIndex = 1:numOfFineBins
            % Calculate fine frequency bin
            fineFreqBins(fineBinIndex) = freqBins(freqBin) + ...
                settings.acqSearchStep/2 - fineSearchStep * (fineBinIndex - 1);

            % Generate carrier for this fine frequency
            sigCarr40cm = exp(-1i * fineFreqBins(fineBinIndex) * finePhasePoints);

            % Wipe off code and carrier
            basebandSig = sig40cm .* caCode40ms .* sigCarr40cm;

            % Coherent integration for each code period
            for index = 1:40
                sumPerCode(index) = sum(basebandSig( samplesPerCode * ...
                    (index - 1) + 1 : samplesPerCode * index ));
            end

            % Search for navigation bit edge (20 possible positions)
            maxPower = 0;
            for comIndex = 1:20
                % Power for 20ms coherent integration
                comPower = abs(sum(sumPerCode(comIndex:comIndex+19)));
                maxPower = max(maxPower, comPower);
            end
            fineResult(fineBinIndex) = maxPower;
        end

        % Find the fine frequency with maximum correlation
        [~, maxFinBin] = max(fineResult);
        acqResults.carrFreq(PRN) = fineFreqBins(maxFinBin);
        acqResults.codePhase(PRN) = codePhase;

        % Signal found, if IF =0 just change to 1 Hz to allow processing
        if(acqResults.carrFreq(PRN) == 0)
            acqResults.carrFreq(PRN) = 1;
        end

    else
        % No signal detected for this PRN
        fprintf('. ');
    end
end
fprintf(')\n');
end

%% Helper Functions ====================================================

function freqBins = compressiveDopplerRecovery(signal, settings)
    % Simplified frequency estimation without compressive sensing
    % For actual implementation, use proper compressive sensing methods
    freqStep = settings.acqSearchStep;
    freqBins = (settings.IF - settings.acqSearchBand):freqStep:...
               (settings.IF + settings.acqSearchBand);
end

function filteredSignal = cognitiveNoiseSuppression(signal)
    % Modified to handle real-valued signals only
    % Wavelet denoising
    filteredSignal = wden(signal, 'modwtsqtwolog', 's', 'mln', 4, 'sym8');

    % Additional Kalman filtering
    % filteredSignal = kalmanFilter(filteredSignal);
    % filteredSignal=filteredSignal';
end

function resampledSignal = resampleSignal(signal, settings)
    % Resample with proper handling of sampling rates
    resamplingFactor = settings.resamplingFreq / settings.samplingFreq;
    resampledSignal = resample(signal, resamplingFactor, 1);
end

function filteredSignal = kalmanFilter(signal)
    % PROPER KALMAN FILTER IMPLEMENTATION FOR SIGNAL PROCESSING
    % Input:  signal - 1D signal vector (real-valued)
    % Output: filteredSignal - Kalman filtered output

    n = length(signal);
    filteredSignal = zeros(n,1);

    % State representation (scalar system)
    F = 1;  % State transition (identity for scalar)
    H = 1;  % Measurement matrix

    % Noise covariances (tune these for your application)
    Q = 1e-5;  % Process noise covariance
    R = 0.01;  % Measurement noise covariance

    % Initialize state and covariance
    x_est = signal(1);  % Initial state = first measurement
    P = 1;             % Initial error covariance

    filteredSignal(1) = x_est;

    for k = 2:n
        % --- PREDICTION STEP ---
        x_pred = F * x_est;          % State prediction
        P_pred = F * P * F' + Q;    % Covariance prediction

        % --- UPDATE STEP ---
        % Innovation (measurement residual)
        y = signal(k) - H * x_pred;

        % Innovation covariance
        S = H * P_pred * H' + R;

        % Optimal Kalman gain
        K = (P_pred * H') / S;

        % Updated state estimate
        x_est = x_pred + K * y;

        % Updated covariance estimate (Joseph form for stability)
        I = 1;  % Identity for scalar case
        P = (I - K*H) * P_pred * (I - K*H)' + K*R*K';

        % Store filtered value
        filteredSignal(k) = x_est;
    end
end