function [trackResults, channel] = tracking_par(fid, channel, settings) %#ok<INUSL>
%TRACKING_PAR Code and carrier tracking (and CAFs) with the channels in parallel.
%
%   [trackResults, channel] = tracking_par(fid, channel, settings)
%
%   Same computation as tracking_o.m, but every satellite channel is tracked
%   on its own parallel worker (Parallel Computing Toolbox, parfor). The
%   channels are independent, so the results are the same as with
%   tracking_o.m (up to floating-point rounding: the CAF matrix products may
%   run with a different number of CPU threads). Used by postProcessing when
%   settings.parallelTracking = 1. tracking_o.m is not changed.
%
%   Differences to tracking_o.m (because parfor workers cannot share them):
%     - fid is not used: every worker opens settings.fileName itself.
%     - No waitbar: progress is printed every 10 s of data per channel.
%       Stop with Ctrl+C (closing a waitbar no longer cancels).
%     - If a channel runs out of data, only that channel stops (status '-');
%       tracking_o.m stopped all remaining channels.
%
%   settings.parallelWorkers: number of workers, 0 = automatic (one per
%   tracked channel, at most the number of physical CPU cores). The CPU cores
%   are shared between the workers (NumThreads per worker), because the CAF
%   matrix products use several threads.
%
%   Inputs/outputs: as tracking_o.m.

%% Result structure of one channel (same fields and order as tracking_o.m) ====
tmpl.status         = '-';
tmpl.absoluteSample = zeros(1, settings.msToProcess);
tmpl.codeFreq       = inf(1, settings.msToProcess);
tmpl.carrFreq       = inf(1, settings.msToProcess);
tmpl.I_P            = zeros(1, settings.msToProcess);
tmpl.I_E            = zeros(1, settings.msToProcess);
tmpl.I_L            = zeros(1, settings.msToProcess);
tmpl.Q_E            = zeros(1, settings.msToProcess);
tmpl.Q_P            = zeros(1, settings.msToProcess);
tmpl.Q_L            = zeros(1, settings.msToProcess);
tmpl.dllDiscr       = inf(1, settings.msToProcess);
tmpl.dllDiscrFilt   = inf(1, settings.msToProcess);
tmpl.pllDiscr       = inf(1, settings.msToProcess);
tmpl.pllDiscrFilt   = inf(1, settings.msToProcess);
tmpl.remCodePhase   = inf(1, settings.msToProcess);
tmpl.remCarrPhase   = inf(1, settings.msToProcess);
tmpl.CNo.VSMValue   = zeros(1, floor(settings.msToProcess/settings.CNo.VSMinterval));
tmpl.CNo.VSMIndex   = zeros(1, floor(settings.msToProcess/settings.CNo.VSMinterval));
tmpl.CAF            = [];
tmpl.CAFIndex       = [];
tmpl.CAFtau         = [];
tmpl.CAFfreq        = [];
tmpl.PRN            = [];      % tracking_o.m adds this field last as well

nCh = settings.numberOfChannels;
trackResults = repmat(tmpl, 1, nCh);

%% Parallel pool ==============================================================
active = find([channel(1:nCh).PRN] ~= 0);
if isempty(active)
    return
end
nWorkers = numel(active);
if isfield(settings, 'parallelWorkers') && settings.parallelWorkers > 0
    nWorkers = min(nWorkers, settings.parallelWorkers);
end
nCores   = feature('numcores');
nWorkers = max(1, min(nWorkers, nCores));
pool = gcp('nocreate');
if isempty(pool) || pool.NumWorkers ~= nWorkers
    delete(pool);
    cluster = parcluster('Processes');
    cluster.NumThreads = max(1, floor(nCores / nWorkers));
    fprintf('   Starting %d parallel workers (%d CPU thread(s) each)...\n', ...
            nWorkers, cluster.NumThreads);
    parpool(cluster, nWorkers);
end
fprintf('   Tracking %d channel(s) in parallel (PRN %s)\n', numel(active), ...
        num2str([channel(active).PRN]));

% Progress messages from the workers are printed by the client
progress = parallel.pool.DataQueue;
listener = afterEach(progress, @(msg) fprintf('%s\n', msg));

%% Track the channels =========================================================
chList = channel(1:nCh);
parfor channelNr = 1:nCh
    if chList(channelNr).PRN ~= 0
        trackResults(channelNr) = trackOneChannel(chList(channelNr), tmpl, settings, progress);
    else
        trackResults(channelNr) = tmpl;
    end
end
delete(listener);
fprintf('   Parallel tracking finished.\n');
end


function tr = trackOneChannel(ch, tr, settings, progress)
%TRACKONECHANNEL Tracking of one channel: the loop body of tracking_o.m.

%--- Same initialisation as tracking_o.m ---------------------------------------
codePeriods  = settings.msToProcess;
earlyLateSpc = settings.dllCorrelatorSpacing;
PDIcode = settings.intTime;
[tau1code, tau2code] = calcLoopCoef(settings.dllNoiseBandwidth, ...
    settings.dllDampingRatio, 1.0);
PDIcarr = settings.intTime;
[tau1carr, tau2carr] = calcLoopCoef(settings.pllNoiseBandwidth, ...
                                    settings.pllDampingRatio, 0.25);
if (settings.fileType==1)
    dataAdaptCoeff=1;
else
    dataAdaptCoeff=2;
end

% Every worker opens the data file itself
[fid, message] = fopen(settings.fileName, 'rb');
if fid < 0
    error('tracking_par: cannot open %s: %s', settings.fileName, message);
end
closeFile = onCleanup(@() fclose(fid));

tr.PRN = ch.PRN;

if strcmp(settings.dataType,'int16')
    fseek(fid, ...
        dataAdaptCoeff*(settings.skipNumberOfBytes + (ch.codePhase-1)*2), ...
        'bof');
else
    fseek(fid, ...
        dataAdaptCoeff*(settings.skipNumberOfBytes + ch.codePhase-1), ...
        'bof');
end

caCode = generateCAcode(ch.PRN);
caCode = [caCode(1023) caCode caCode(1)];

codeFreq      = settings.codeFreqBasis;
remCodePhase  = 0.0;
carrFreq      = ch.acquiredFreq;
carrFreqBasis = ch.acquiredFreq;
remCarrPhase  = 0.0;
oldCodeNco   = 0.0;
oldCodeError = 0.0;
oldCarrNco   = 0.0;
oldCarrError = 0.0;
vsmCnt  = 0; CNo = '0';

doCAF = settings.CAF.enable && (isempty(settings.CAF.PRNList) || ...
        any(settings.CAF.PRNList == ch.PRN));
if doCAF
    cafCfg   = cafSetup(ch.PRN, settings);
    nCAF     = floor(codePeriods / cafCfg.nonCohMs);
    tr.CAF      = zeros(cafCfg.nTau, cafCfg.nFreq, nCAF, 'single');
    tr.CAFIndex = zeros(1, nCAF);
    tr.CAFtau   = cafCfg.tauOff.';
    tr.CAFfreq  = cafCfg.fOff;
    cafAcc   = zeros(cafCfg.nTau, cafCfg.nFreq);
    cafMsCnt = 0;
    cafCnt   = 0;
end

%=== Process the number of specified code periods ==============================
for loopCnt = 1:codePeriods

    % Progress every 10 s of data (instead of the waitbar)
    if rem(loopCnt, 10000) == 0
        send(progress, sprintf('   PRN %2d: %6d of %d ms (%3.0f%%), C/No %s dB-Hz', ...
             ch.PRN, loopCnt, codePeriods, 100*loopCnt/codePeriods, CNo));
    end

    %% Read next block of data -------------------------------------------------
    if strcmp(settings.dataType,'int16')
        tr.absoluteSample(loopCnt) = (ftell(fid))/dataAdaptCoeff/2;
    else
        tr.absoluteSample(loopCnt) = (ftell(fid))/dataAdaptCoeff;
    end
    codePhaseStep = codeFreq / settings.samplingFreq;
    blksize = ceil((settings.codeLength-remCodePhase) / codePhaseStep);
    [rawSignal, samplesRead] = fread(fid, ...
        dataAdaptCoeff*blksize, settings.dataType);
    rawSignal = rawSignal';
    if (dataAdaptCoeff==2)
        rawSignal1=rawSignal(1:2:end);
        rawSignal2=rawSignal(2:2:end);
        rawSignal = rawSignal1 + 1i .* rawSignal2;
    end
    if (samplesRead ~= dataAdaptCoeff*blksize)
        send(progress, sprintf(['   PRN %2d: not able to read the specified number ' ...
             'of samples for tracking, channel stopped at %d ms'], ch.PRN, loopCnt));
        return      % status stays '-', as in tracking_o.m
    end

    %% Code phase tracking information -----------------------------------------
    tr.remCodePhase(loopCnt) = remCodePhase;
    tcode       = (remCodePhase-earlyLateSpc) : ...
        codePhaseStep : ...
        ((blksize-1)*codePhaseStep+remCodePhase-earlyLateSpc);
    tcode2      = ceil(tcode) + 1;
    earlyCode   = caCode(tcode2);
    tcode       = (remCodePhase+earlyLateSpc) : ...
        codePhaseStep : ...
        ((blksize-1)*codePhaseStep+remCodePhase+earlyLateSpc);
    tcode2      = ceil(tcode) + 1;
    lateCode    = caCode(tcode2);
    tcode       = remCodePhase : ...
        codePhaseStep : ...
        ((blksize-1)*codePhaseStep+remCodePhase);
    tcode2      = ceil(tcode) + 1;
    promptCode  = caCode(tcode2);
    remCodePhase = (tcode(blksize) + codePhaseStep) - settings.codeLength;

    %% Carrier mixing ------------------------------------------------------------
    tr.remCarrPhase(loopCnt) = remCarrPhase;
    time    = (0:blksize) ./ settings.samplingFreq;
    trigarg = ((carrFreq * 2.0 * pi) .* time) + remCarrPhase;
    remCarrPhase = rem(trigarg(blksize+1), (2 * pi));
    carrsig = exp(-1i .* trigarg(1:blksize));

    %% Correlation ---------------------------------------------------------------
    iBasebandSignal = real(carrsig .* rawSignal);
    qBasebandSignal = imag(carrsig .* rawSignal);
    I_E = sum(earlyCode  .* iBasebandSignal);
    Q_E = sum(earlyCode  .* qBasebandSignal);
    I_P = sum(promptCode .* iBasebandSignal);
    Q_P = sum(promptCode .* qBasebandSignal);
    I_L = sum(lateCode   .* iBasebandSignal);
    Q_L = sum(lateCode   .* qBasebandSignal);

    %% CAF on the code-delay x Doppler grid (as tracking_o.m) --------------------
    if doCAF
        cafAcc   = cafAcc + cafCorrelate(rawSignal, carrsig, tcode, cafCfg);
        cafMsCnt = cafMsCnt + 1;
        if cafMsCnt == cafCfg.nonCohMs
            cafCnt = cafCnt + 1;
            tr.CAF(:,:,cafCnt)  = single(cafAcc);
            tr.CAFIndex(cafCnt) = loopCnt;
            cafAcc(:) = 0;
            cafMsCnt  = 0;
        end
    end

    %% PLL ------------------------------------------------------------------------
    carrError = atan(Q_P / I_P) / (2.0 * pi);
    carrNco = oldCarrNco + (tau2carr/tau1carr) * ...
        (carrError - oldCarrError) + carrError * (PDIcarr/tau1carr);
    oldCarrNco   = carrNco;
    oldCarrError = carrError;
    tr.carrFreq(loopCnt) = carrFreq;
    carrFreq = carrFreqBasis + carrNco;

    %% DLL ------------------------------------------------------------------------
    codeError = (sqrt(I_E * I_E + Q_E * Q_E) - sqrt(I_L * I_L + Q_L * Q_L)) / ...
        (sqrt(I_E * I_E + Q_E * Q_E) + sqrt(I_L * I_L + Q_L * Q_L));
    codeNco = oldCodeNco + (tau2code/tau1code) * ...
        (codeError - oldCodeError) + codeError * (PDIcode/tau1code);
    oldCodeNco   = codeNco;
    oldCodeError = codeError;
    tr.codeFreq(loopCnt) = codeFreq;
    codeFreq = settings.codeFreqBasis - codeNco;

    %% Record ---------------------------------------------------------------------
    tr.dllDiscr(loopCnt)       = codeError;
    tr.dllDiscrFilt(loopCnt)   = codeNco;
    tr.pllDiscr(loopCnt)       = carrError;
    tr.pllDiscrFilt(loopCnt)   = carrNco;
    tr.I_E(loopCnt) = I_E;
    tr.I_P(loopCnt) = I_P;
    tr.I_L(loopCnt) = I_L;
    tr.Q_E(loopCnt) = Q_E;
    tr.Q_P(loopCnt) = Q_P;
    tr.Q_L(loopCnt) = Q_L;

    %% C/No -------------------------------------------------------------------------
    if (rem(loopCnt,settings.CNo.VSMinterval)==0)
        vsmCnt=vsmCnt+1;
        CNoValue=CNoVSM(tr.I_P(loopCnt-settings.CNo.VSMinterval+1:loopCnt),...
            tr.Q_P(loopCnt-settings.CNo.VSMinterval+1:loopCnt),settings.CNo.accTime);
        tr.CNo.VSMValue(vsmCnt)=CNoValue;
        tr.CNo.VSMIndex(vsmCnt)=loopCnt;
        CNo=int2str(CNoValue);
    end
end % for loopCnt

tr.status = ch.status;
send(progress, sprintf('   PRN %2d: done (%d ms)', ch.PRN, codePeriods));
end
