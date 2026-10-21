% function acqResults = acquisition(longSignal, settings)
%     % Function performs cold start acquisition on the collected "data".
%     % It searches for GPS signals of all satellites, which are listed in field
%     % "acqSatelliteList" in the settings structure. Function saves code phase
%     % and frequency of the detected signals in the "acqResults" structure.
% 
%     %% Condition input signal to speed up acquisition ===================
%     if (settings.samplingFreq > settings.resamplingThreshold && ...
%             settings.resamplingflag == 1)
%         % Resampling strategy (same as in your original code) ...
%     end
% 
%     %% Initialization ===================================================
%     samplesPerCode = round(settings.samplingFreq / ...
%         (settings.codeFreqBasis / settings.codeLength));
%     ts = 1 / settings.samplingFreq;
%     phasePoints = (0 : (samplesPerCode * 2 -1)) * 2 * pi * ts;
%     numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;
%     coarseFreqBin = zeros(1, numberOfFreqBins);
%     acqResults.carrFreq = zeros(1, 32);
%     acqResults.codePhase = zeros(1, 32);
%     acqResults.peakMetric = zeros(1, 32);
%     fineSearchStep = 25;
%     numOfFineBins = round(settings.acqSearchStep / fineSearchStep) + 1;
%     fineFreqBins = zeros(1, numOfFineBins);
%     fineResult = zeros(1, numOfFineBins);
%     sumPerCode = zeros(1, 40);
%     finePhasePoints = (0 : (40 * samplesPerCode - 1)) * 2 * pi * ts;
%     sigPower = sqrt(var(longSignal(1:samplesPerCode)) * samplesPerCode);
% 
%     fprintf('(');
%     
%     % Perform search for all listed PRN numbers ...
%     for PRN = settings.acqSatelliteList
%         %% Coarse acquisition using PCPS Tong method ========================
%         
%         % Generate C/A codes and sample them according to the sampling freq.
% %         caCodesTable = makeCaTable(PRN, settings);
%         caCode = generateCAcode(PRN);
%         codeValueIndex = floor((ts * (0 :samplesPerCode -1)) / ...
%             (1/settings.codeFreqBasis));
%         % C/A code samples
%         caCode40ms = caCode(rem(codeValueIndex, settings.codeLength) + 1);
% 
% %         caCodes2ms = [caCodesTable zeros(1, samplesPerCode)];
%         results = zeros(numberOfFreqBins, samplesPerCode * 2);
% 
%         % Perform DFT of C/A code
%         caCodeFreqDom = conj(fft(caCode40ms));
% 
%         % PCPS Tong method: Use parallel correlation search
%         [maxCorrelation, bestCodePhase, bestDopplerFreq] = pcpsTongSearch(longSignal, settings, caCodeFreqDom, phasePoints, numberOfFreqBins);
% 
%         %% After PCPS Tong method, check for detected signal =================
%         peakMetric = maxCorrelation / (sigPower*10);
%         acqResults.peakMetric(PRN) = peakMetric;
% 
%         % If peakMetric exceeds the threshold, proceed with fine acquisition
%         if peakMetric > settings.acqThreshold
%             fprintf('%02d ', PRN);
%             disp(peakMetric);
% 
%             % Fine frequency search based on PCPS Tong results
%             [acqResults.carrFreq(PRN), acqResults.codePhase(PRN)] = fineAcquisition(longSignal, settings, bestCodePhase, bestDopplerFreq);
% 
%         else
%             fprintf('. ');
%         end
%     end
%     
%     % Acquisition is complete
%     fprintf(')\n');
% end
% 
% 
% %% PCPS Tong method for Doppler and Code Phase Search ========================
% function [maxCorrelation, bestCodePhase, bestDopplerFreq,acqCoarseBin] = pcpsTongSearch(longSignal, settings, caCodeFreqDom, phasePoints, numberOfFreqBins)
%     % PCPS Tong method for Doppler frequency and code phase search
% 
%     fs = settings.samplingFreq;
%     IF = settings.IF;
%     segmentLength = 93; % Segment length in chips
% %     segmentSamples = floor(segmentLength * fs / settings.codeLength);
%     segmentSamples =  round(settings.samplingFreq / ...
%         (settings.codeFreqBasis / settings.codeLength));
%     numSegments = floor(settings.codeLength / segmentLength);
% 
%     % Initialize results for Doppler and Code Phase
%     maxCorrelation = 0;
%     bestCodePhase = 0;
%     bestDopplerFreq = 0;
%     sumcorrelationSum=zeros(numberOfFreqBins,segmentSamples);
%     doppler=zeros(numberOfFreqBins,1);
%     t = (0:segmentSamples - 1) / fs;
%     % Frequency bin search loop
%     for freqBinIndex = 1:numberOfFreqBins
%         dopplerFreq = IF + (freqBinIndex - (numberOfFreqBins + 1) / 2) * settings.acqSearchStep;
%         doppler(freqBinIndex)=dopplerFreq;
%         
%         % Generate carrier for the Doppler-shifted frequency
%         
%         carrierSignal = exp(-1i * 2 * pi * dopplerFreq * t);
% 
%         % Initialize correlation accumulation
%         correlationSum = zeros(1, segmentSamples);
% 
%         % Process each segment
%         for segmentIdx = 1:numSegments
%             segmentStart = (segmentIdx - 1) * segmentSamples + 1;
%             segmentEnd = segmentIdx * segmentSamples;
% 
%             % Ensure segmentEnd does not exceed the length of longSignal
%             segmentEnd = min(segmentEnd, length(longSignal));
% 
%             % Extract the signal segment (handle cases where the last segment is smaller)
%             if segmentStart <= length(longSignal)
%                 signalSegment = longSignal(segmentStart:segmentEnd);
%                 % If the last segment is shorter, pad with zeros
%                 if length(signalSegment) < segmentSamples
%                     signalSegment = [signalSegment, zeros(1, segmentSamples - length(signalSegment))];
%                 end
%             else
%                 % If the segmentStart is out of bounds (e.g., for the last segment)
%                 signalSegment = zeros(1, segmentSamples);
%             end
% 
%             % Mix signal to baseband for Doppler shift
%             basebandSignal = signalSegment .* carrierSignal;
% 
%             % Perform FFT and correlation
%             signalFFT = fft(basebandSignal);
%             segmentCorrelation = ifft(signalFFT .* conj(caCodeFreqDom));
% 
%             % Accumulate correlations
%             correlationSum = correlationSum + abs(segmentCorrelation);
%             
%         end
%         sumcorrelationSum(freqBinIndex,:)=correlationSum;
%     end
%     [~, acqCoarseBin] = max(max(sumcorrelationSum, [], 2));
%     % Find code phase of the same correlation peak
%     [peakSize, codePhase] = max(max(sumcorrelationSum));
% 
% 
%     % Update maximum correlation and best code phase
%     if peakSize > maxCorrelation
%         maxCorrelation = peakSize;
%         bestCodePhase = codePhase;
%         bestDopplerFreq = doppler(acqCoarseBin);
%     end
% end
% 
% 
% %% Fine acquisition function ============================================
% function [bestCarrierFreq, bestCodePhase] = fineAcquisition(longSignal, settings, bestCodePhase, bestDopplerFreq)
%     % Perform fine acquisition using fine frequency search and coherent integration
% 
%     fineSearchStep = 25;
%     fs = settings.samplingFreq;
%     samplesPerCode = round(fs / (settings.codeFreqBasis / settings.codeLength));
%     fineFreqBins = zeros(1, round(settings.acqSearchStep / fineSearchStep) + 1);
%     fineResult = zeros(1, length(fineFreqBins));
%     finePhasePoints = (0 : (40 * samplesPerCode - 1)) * 2 * pi / fs;
% 
%     % Prepare for fine search over Doppler frequencies
%     for fineBinIndex = 1:length(fineFreqBins)
%         fineFreqBins(fineBinIndex) = bestDopplerFreq + settings.acqSearchStep / 2 - fineSearchStep * (fineBinIndex - 1);
%         carrierSignal = exp(-1i * fineFreqBins(fineBinIndex) * finePhasePoints);
%         signalSegment = longSignal(bestCodePhase : bestCodePhase + 40 * samplesPerCode - 1);
%         signalSegment=signalSegment.* carrierSignal;
% 
%         % Coherent integration for fine search
%         sumPerCode = zeros(1, 40);
%         for index = 1:40
%             sumPerCode(index) = sum(signalSegment(samplesPerCode * (index - 1) + 1 : samplesPerCode * index) );
%         end
% 
%         % Find the maximum coherent integration power
%         fineResult(fineBinIndex) = max(abs(sum(sumPerCode)));
%     end
% 
%     % Find the best fine frequency bin and corresponding carrier frequency
%     [~, maxBinIndex] = max(fineResult);
%     bestCarrierFreq = fineFreqBins(maxBinIndex);
%     bestCodePhase = bestCodePhase;
% end



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%





%PCPS TONG working
function acqResults = acquisition(longSignal, settings)
    % Function performs cold start acquisition on the collected "data".
    % It searches for GPS signals of all satellites, which are listed in 
    % field "acqSatelliteList" in the settings structure. It saves code 
    % phase and frequency of the detected signals in the "acqResults" structure.

    % Initialize counters for Tong detector (up/down counter and max dwell counter)
    maxDwellTime = 50;  % Maximum number of dwells before declaring absence (adjust as needed)
    upDownCounter = 0;   % Up/Down counter for detecting signal presence
    maxCount = 5;        % Maximum threshold for declaring signal present
    minCount = -5;       % Minimum threshold for declaring signal absent

    %% Initialization ===================================================
    samplesPerCode = round(settings.samplingFreq / (settings.codeFreqBasis / settings.codeLength));
    ts = 1 / settings.samplingFreq;
    phasePoints = (0 : (samplesPerCode * 2 - 1)) * 2 * pi * ts;
    numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;
    coarseFreqBin = zeros(1, numberOfFreqBins);

    fineSearchStep = 25;
    % Number of the frequency bins for fine acquisition
    numOfFineBins = round(settings.acqSearchStep/ fineSearchStep) + 1;
    % Carrier frequencies of the fine frequency bins
    fineFreqBins = zeros(1, numOfFineBins);
    % Correlation values for all fine frequency bins
    fineResult = zeros(1,numOfFineBins);
    % Coherent integration for each of 40 codes
    sumPerCode = zeros(1,40); 
    % Phase points of the local carrier wave
    finePhasePoints = (0 : (40*samplesPerCode-1)) * 2 * pi * ts;

    % Initialize acqResults ------------------------------------------------
    acqResults.carrFreq = zeros(1, 32);
    acqResults.codePhase = zeros(1, 32);
    acqResults.peakMetric = zeros(1, 32);

    % Signal power for threshold calculation
    sigPower = sqrt(var(longSignal(1:samplesPerCode)) * samplesPerCode);

    %% Perform search for all listed PRN numbers ...
    fprintf('(');
    for PRN = settings.acqSatelliteList
        %% Coarse acquisition ===========================================
        caCode = generateCAcode(PRN);
        % C/A code sample index
        codeValueIndex = floor((ts * (0 : 2*samplesPerCode -1)) / ...
            (1/settings.codeFreqBasis));
        % C/A code samples
        caCodes2ms = caCode(rem(codeValueIndex, settings.codeLength) + 1);
        results = zeros(numberOfFreqBins, samplesPerCode * 2);
        caCodeFreqDom = conj(fft(caCodes2ms));

        % Perform DFT of C/A code and correlation for all frequency bins
        for freqBinIndex = 1:numberOfFreqBins
            coarseFreqBin(freqBinIndex) = settings.IF + settings.acqSearchBand - settings.acqSearchStep * (freqBinIndex - 1);
            sigCarr = exp(-1i * coarseFreqBin(freqBinIndex) * phasePoints);
            for nonCohIndex = 1:settings.acqNonCohTime
                signal = longSignal((nonCohIndex - 1) * samplesPerCode + 1 : (nonCohIndex + 1) * samplesPerCode);
                I = real(sigCarr .* signal);
                Q = imag(sigCarr .* signal);
                IQfreqDom = fft(I + 1i * Q);
                convCodeIQ = IQfreqDom .* caCodeFreqDom;
                cohRresult = abs(ifft(convCodeIQ));
                results(freqBinIndex, :) = results(freqBinIndex, :) + cohRresult;
            end
        end

        %% Look for correlation peaks for coarse acquisition ============ 
        [~, acqCoarseBin] = max(max(results, [], 2));
        [peakSize, codePhase] = max(max(results));

        %--- Find 1 chip wide C/A code phase exclude range around the peak ----
        samplesPerCodeChip   = round(settings.samplingFreq / settings.codeFreqBasis);
        excludeRangeIndex1 = codePhase - samplesPerCodeChip;
        excludeRangeIndex2 = codePhase + samplesPerCodeChip;
    
        %--- Correct C/A code phase exclude range if the range includes array
        %boundaries
        if excludeRangeIndex1 < 2
            codePhaseRange = excludeRangeIndex2 : ...
                             (samplesPerCode + excludeRangeIndex1);
                             
        elseif excludeRangeIndex2 >= samplesPerCode
            codePhaseRange = (excludeRangeIndex2 - samplesPerCode) : ...
                             excludeRangeIndex1;
        else
            codePhaseRange = [1:excludeRangeIndex1, ...
                              excludeRangeIndex2 : samplesPerCode];
        end
    
        %--- Find the second highest correlation peak in the same freq. bin ---
        secondPeakSize = max(results(acqCoarseBin, codePhaseRange));
    
        %--- Store result -----------------------------------------------------
        acqResults.peakMetric(PRN) = peakSize/secondPeakSize;
%         acqResults.peakMetric(PRN) = peakSize / sigPower / settings.acqNonCohTime;

        %% Use Tong Detector Logic =========================================
        if acqResults.peakMetric(PRN) > settings.acqThreshold
            % Initialize counters for Tong detection
            upDownCounter = 0;   % Reset the counter at the start of each satellite
            dwellCount = 0;      % Count the number of dwells

            % Search in a sliding window (or multiple code periods)
            while dwellCount < maxDwellTime
                % Simulate acquisition over multiple periods (non-coherent accumulation)
                results(dwellCount + 1) = acqResults.peakMetric(PRN);  % Accumulate results over dwells
                
                if results(dwellCount + 1) > settings.acqThreshold
                    % Increment up counter if peak exceeds threshold
                    upDownCounter = upDownCounter + 1;
                    if upDownCounter >= maxCount
                        % Signal detected, terminate search
%                         acqResults.carrFreq(PRN) = coarseFreqBin(acqCoarseBin);
%                         acqResults.codePhase(PRN) = codePhase;
                        caCode = generateCAcode(PRN);
                        codeValueIndex = floor((ts * (0 : 40*samplesPerCode -1)) / ...
                            (1/settings.codeFreqBasis));
                        caCode40ms = caCode(rem(codeValueIndex, settings.codeLength) + 1);
                        
                        sig40cm = longSignal(codePhase:codePhase + 40*samplesPerCode -1);
                        
                        for fineBinIndex = 1 : numOfFineBins
                            fineFreqBins(fineBinIndex) = coarseFreqBin(acqCoarseBin) + ...
                                settings.acqSearchStep/2 - fineSearchStep * (fineBinIndex - 1);
                            sigCarr40cm = exp(-1i * fineFreqBins(fineBinIndex) * finePhasePoints);
                            basebandSig = sig40cm .* caCode40ms.*sigCarr40cm;
                            
                            for index = 1:40
                                sumPerCode(index) = sum(basebandSig( samplesPerCode * ...
                                    (index - 1) + 1 : samplesPerCode * index  ));
                            end
                
                            maxPower = 0;
                            for comIndex = 1:20
                                comPower = abs(sum(sumPerCode(comIndex:comIndex+19)));
                                maxPower = max(maxPower, comPower);
                            end
                            fineResult(fineBinIndex) = maxPower;
                        end
                        
                        [~, maxFinBin] = max(fineResult);
                        acqResults.carrFreq(PRN) = fineFreqBins(maxFinBin);
                        acqResults.codePhase(PRN) = codePhase;
                        
                        if(acqResults.carrFreq(PRN) == 0)
                            acqResults.carrFreq(PRN) = 1;
                        end
                        fprintf('%02d           %.4f\n', PRN, acqResults.peakMetric(PRN));

                        break;
                    end
                else
                    % Decrement down counter if peak is below threshold
                    upDownCounter = upDownCounter - 1;
                    if upDownCounter <= minCount
                        % Signal absent, terminate search
                        acqResults.carrFreq(PRN) = 0;  % No signal detected
                        fprintf('%02d No signal\n', PRN);
                        break;
                    end
                end

                dwellCount = dwellCount + 1;
            end  % While dwellCount
        else
            fprintf('. ');
        end  % if peakMetric > threshold

    end  % for PRN

    % End acquisition
    fprintf(')\n');
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%




%CDC-------
% function acqResults = acquisition(longSignal, settings)
% % Function performs cold start acquisition on the collected "data". It
% % searches for GPS signals of all satellites, which are listed in the field
% % "acqSatelliteList" in the settings structure. Function saves code phase
% % and frequency of the detected signals in the "acqResults" structure.
% 
% % acqResults = acquisition(longSignal, settings)
% 
% %   Inputs:
% %       longSignal    - 11 ms of raw signal from the front-end
% %       settings      - Receiver settings. Provides information about
% %                       sampling and intermediate frequencies and other
% %                       parameters including the list of the satellites to
% %                       be acquired.
% %   Outputs:
% %       acqResults    - Function saves code phases and frequencies of the
% %                       detected signals in the "acqResults" structure. 
% %                       The field "carrFreq" is set to 0 if the signal is
% %                       not detected for the given PRN number.
% 
% %% Initialization and Pre-processing
% 
% % If input IF signal freq. is too high, a resampling strategy is applied
% if (settings.samplingFreq > settings.resamplingThreshold && settings.resamplingflag == 1)
%     %--- Resampling and filtering logic (already defined in your code)
% end
% 
% %% CDC Implementation (Code Delay Compensation)
% 
% % Carrier Doppler shift scale factor
% dopplerScaleFactor = 10;  % Initial scale factor (this can be adjusted based on relative velocity)
% samplesPerCode = round(settings.samplingFreq / (settings.codeFreqBasis / settings.codeLength));
% % CDC assumes that Doppler effect on the code chipping rate is much smaller than the L-band carrier frequency
% % Let's assume a Doppler shift scaling factor for the code rate
% % The code Doppler can be derived from the carrier Doppler as follows:
% dopplerShift=5000;
% codeDoppler = dopplerShift / settings.codeFreqBasis;
% ts = 1 / settings.samplingFreq;
% phasePoints = (0 : (samplesPerCode * 2 - 1)) * 2 * pi * ts;
% numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;
% coarseFreqBin = zeros(1, numberOfFreqBins);
% 
% acqResults.carrFreq = zeros(1, 32);
% acqResults.codePhase = zeros(1, 32);
% acqResults.peakMetric = zeros(1, 32);
% 
% sigPower = sqrt(var(longSignal(1:samplesPerCode)) * samplesPerCode);
% % Apply Code Delay Compensation to the incoming signal
% longSignal = applyCDC(longSignal, codeDoppler, settings);
% 
% %% Start Acquisition Process for each PRN
% 
% fprintf('(');
% for PRN = settings.acqSatelliteList
%     % Coarse Acquisition
%     caCodesTable = makeCaTable(PRN, settings);
%     caCodes2ms = [caCodesTable zeros(1, samplesPerCode)];
%     results = zeros(numberOfFreqBins, samplesPerCode * 2);
%     caCodeFreqDom = conj(fft(caCodes2ms));
% 
%     % Perform correlation for different frequency bins
%     for freqBinIndex = 1:numberOfFreqBins
%         coarseFreqBin(freqBinIndex) = settings.IF + settings.acqSearchBand - settings.acqSearchStep * (freqBinIndex - 1);
%         sigCarr = exp(-1i * coarseFreqBin(freqBinIndex) * phasePoints);
%         
%         for nonCohIndex = 1:settings.acqNonCohTime
%             signal = longSignal((nonCohIndex - 1) * samplesPerCode + 1 : (nonCohIndex + 1) * samplesPerCode);
%             I = real(sigCarr .* signal);
%             Q = imag(sigCarr .* signal);
%             IQfreqDom = fft(I + 1i * Q);
%             convCodeIQ = IQfreqDom .* caCodeFreqDom;
%             cohRresult = abs(ifft(convCodeIQ));
%             results(freqBinIndex, :) = results(freqBinIndex, :) + cohRresult;
%         end
%     end
% 
%     %% Coarse Acquisition Results
% 
%     [~, acqCoarseBin] = max(max(results, [], 2));
%     [peakSize, codePhase] = max(max(results));
% %--- Find 1 chip wide C/A code phase exclude range around the peak ----
%     samplesPerCodeChip   = round(settings.samplingFreq / settings.codeFreqBasis);
%     excludeRangeIndex1 = codePhase - samplesPerCodeChip;
%     excludeRangeIndex2 = codePhase + samplesPerCodeChip;
% 
%     %--- Correct C/A code phase exclude range if the range includes array
%     %boundaries
%     if excludeRangeIndex1 < 2
%         codePhaseRange = excludeRangeIndex2 : ...
%                          (samplesPerCode + excludeRangeIndex1);
%                          
%     elseif excludeRangeIndex2 >= samplesPerCode
%         codePhaseRange = (excludeRangeIndex2 - samplesPerCode) : ...
%                          excludeRangeIndex1;
%     else
%         codePhaseRange = [1:excludeRangeIndex1, ...
%                           excludeRangeIndex2 : samplesPerCode];
%     end
% 
%     %--- Find the second highest correlation peak in the same freq. bin ---
%     secondPeakSize = max(results(acqCoarseBin, codePhaseRange));
% 
%     %--- Store result -----------------------------------------------------
%     acqResults.peakMetric(PRN) = peakSize/secondPeakSize;
% 
% %   acqResults.peakMetric(PRN) = peakSize / sigPower / settings.acqNonCohTime;
% 
%     if acqResults.peakMetric(PRN) > settings.acqThreshold
%         fprintf('%02d ', PRN);
%         disp(acqResults.peakMetric(PRN))
% 
%         % Fine Acquisition
%         fineSearchStep = 25;
%         numOfFineBins = round(settings.acqSearchStep / fineSearchStep) + 1;
%         fineFreqBins = zeros(1, numOfFineBins);
%         fineResult = zeros(1, numOfFineBins);
%         sumPerCode = zeros(1, 40);
%         finePhasePoints = (0 : (40 * samplesPerCode - 1)) * 2 * pi * ts;
% 
%         caCode = generateCAcode(PRN);
%         codeValueIndex = floor((ts * (0 : 40 * samplesPerCode - 1)) / (1 / settings.codeFreqBasis));
%         caCode40ms = caCode(rem(codeValueIndex, settings.codeLength) + 1);
%         sig40cm = longSignal(codePhase : codePhase + 40 * samplesPerCode - 1);
% 
%         for fineBinIndex = 1:numOfFineBins
%             fineFreqBins(fineBinIndex) = coarseFreqBin(acqCoarseBin) + settings.acqSearchStep / 2 - fineSearchStep * (fineBinIndex - 1);
%             sigCarr40cm = exp(-1i * fineFreqBins(fineBinIndex) * finePhasePoints);
%             basebandSig = sig40cm .* caCode40ms .* sigCarr40cm;
% 
%             % Coherent integration for each code
%             for index = 1:40
%                 sumPerCode(index) = sum(basebandSig(samplesPerCode * (index - 1) + 1 : samplesPerCode * index));
%             end
% 
%             maxPower = 0;
%             for comIndex = 1:20
%                 comPower = abs(sum(sumPerCode(comIndex : comIndex + 19)));
%                 maxPower = max(maxPower, comPower);
%             end
% 
%             fineResult(fineBinIndex) = maxPower;
%         end
% 
%         [~, maxFinBin] = max(fineResult);
%         acqResults.carrFreq(PRN) = fineFreqBins(maxFinBin);
%         acqResults.codePhase(PRN) = codePhase;
%         
%         if acqResults.carrFreq(PRN) == 0
%             acqResults.carrFreq(PRN) = 1;
%         end
% 
%         %% Downsampling Recovery
%         if exist('oldFreq', 'var') && settings.resamplingflag == 1
%             acqResults.codePhase(PRN) = floor((codePhase - 1) / settings.samplingFreq * oldFreq) + 1;
%             IF_temp = settings.samplingFreq - settings.IF;
%             doppler = IF_temp - acqResults.carrFreq(PRN);
%             acqResults.carrFreq(PRN) = doppler + oldIF;
%         end
%     else
%         fprintf('. ');
%     end
% end
% 
% fprintf(')\n');
% end
% 
% % CDC function to adjust the received signal for Doppler shift in the code
% function signalOut = applyCDC(signal, codeDoppler, settings)
%     % Code Delay Compensation (CDC) to adjust code Doppler shift
%     % CDC compensates for the Doppler shift on the code chipping rate
%     % by adjusting the frequency of the code accordingly.
%     
%     % Scale the received signal with respect to the Doppler shift on the code
%     % The codeDoppler is derived from the carrier Doppler and affects the code rate
%     nSamples = length(signal);
%     ts = 1 / settings.samplingFreq;
%     t = (0:nSamples-1) * ts;  % Time vector for the signal
%     
%     % Apply Doppler shift on the code rate
%     dopplerSignal = exp(-1i * 2 * pi * codeDoppler * t); 
%     
%     % Adjust the signal for Doppler effect on the code
%     signalOut = signal .* dopplerSignal;
% end
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
