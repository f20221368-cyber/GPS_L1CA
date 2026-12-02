function cafCfg = cafSetup(PRN, settings)
%cafSetup builds the constants needed to compute CAFs for one channel.
%It is called once per channel, before the tracking loop starts.
%
%cafCfg = cafSetup(PRN, settings)
%
%   Inputs:
%       PRN         - PRN number of the satellite tracked in this channel
%       settings    - receiver settings (uses settings.CAF.*)
%   Outputs:
%       cafCfg      - structure with the code/Doppler offset grids, the
%                     padded C/A code and a pre-computed Doppler phasor table
%
%The CAF (Cross Ambiguity Function) is the correlation power evaluated on a
%grid of code-delay and Doppler offsets centred on the current tracking
%point. Rows = code-delay offsets, columns = Doppler offsets.

%--- Code-delay offsets [chips] (column vector, one per CAF row) ----------
nTauSide      = round(settings.CAF.codeSpan / settings.CAF.codeStep);
cafCfg.tauOff = (-nTauSide:nTauSide).' * settings.CAF.codeStep;

%--- Doppler offsets [Hz] (row vector, one per CAF column) ----------------
nFreqSide     = round(settings.CAF.dopplerSpan / settings.CAF.dopplerStep);
cafCfg.fOff   = (-nFreqSide:nFreqSide) * settings.CAF.dopplerStep;

cafCfg.nTau     = numel(cafCfg.tauOff);
cafCfg.nFreq    = numel(cafCfg.fOff);
cafCfg.nonCohMs = settings.CAF.nonCohMs;
cafCfg.fs       = settings.samplingFreq;

%--- C/A code padded on both sides ----------------------------------------
% Tracking pads the code by only 1 chip (enough for +-0.5 chip E/L).
% Shifting the replica by up to +-codeSpan chips needs a wider pad,
% otherwise the code index runs off the ends of the array.
caCode        = generateCAcode(PRN);
cafCfg.pad    = ceil(settings.CAF.codeSpan) + 1;
cafCfg.caW    = [caCode(end-cafCfg.pad+1:end) caCode caCode(1:cafCfg.pad)];

%--- Doppler phasor table -------------------------------------------------
% Column k rotates the (already carrier-wiped) signal by an extra -fOff(k).
% Every 1-ms block starts at t = 0, so the table can be computed once and
% the first blksize rows reused each millisecond.
samplesPerCode  = round(settings.samplingFreq / ...
                        (settings.codeFreqBasis / settings.codeLength));
maxBlk          = ceil(samplesPerCode * 1.01) + 2;
t               = (0:maxBlk-1).' / settings.samplingFreq;   % column [s]
cafCfg.dopTable = exp(-1i * 2 * pi * t * cafCfg.fOff);       % maxBlk x nFreq
