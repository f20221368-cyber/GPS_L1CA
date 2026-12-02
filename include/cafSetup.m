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

%--- Decimation (downsampling) used only inside the CAF -------------------
% D consecutive baseband samples are summed into one, so the CAF works at
% samplingFreq / D. D = 1 means full rate (no decimation).
cafCfg.decimation = settings.CAF.decimation;
if cafCfg.decimation < 1 || cafCfg.decimation ~= round(cafCfg.decimation)
    error('cafSetup: settings.CAF.decimation must be a whole number >= 1');
end
cafCfg.fs       = settings.samplingFreq / cafCfg.decimation;   % CAF sample rate

%--- C/A code padded on both sides ----------------------------------------
% Tracking pads the code by only 1 chip (enough for +-0.5 chip E/L).
% Shifting the replica by up to +-codeSpan chips needs a wider pad,
% otherwise the code index runs off the ends of the array.
caCode        = generateCAcode(PRN);
cafCfg.pad    = ceil(settings.CAF.codeSpan) + 1;
cafCfg.caW    = [caCode(end-cafCfg.pad+1:end) caCode caCode(1:cafCfg.pad)];

%--- Precision of the CAF arrays ------------------------------------------
% single = 4 bytes per value instead of 8: half the memory traffic and a
% faster matrix product. The code table and the Doppler table are stored
% in this precision; MATLAB then computes everything that uses them
% (code replicas, Doppler-shifted signal, correlations) in single too.
cafCfg.useSingle = settings.CAF.useSingle;
if ~ismember(cafCfg.useSingle, [0 1])
    error('cafSetup: settings.CAF.useSingle must be 0 or 1');
end
if cafCfg.useSingle
    cafCfg.caW = single(cafCfg.caW);
end

%--- Doppler phasor table -------------------------------------------------
% Column k rotates the (already carrier-wiped) signal by an extra -fOff(k).
% Every 1-ms block starts at t = 0, so the table can be computed once and
% the first rows reused each millisecond. It is built at the CAF sample
% rate (after decimation), one row per decimated sample.
samplesPerCode  = round(settings.samplingFreq / ...
                        (settings.codeFreqBasis / settings.codeLength));
maxBlk          = ceil(samplesPerCode * 1.01 / cafCfg.decimation) + 2;
t               = (0:maxBlk-1).' / cafCfg.fs;               % column [s]
cafCfg.dopTable = exp(-1i * 2 * pi * t * cafCfg.fOff);       % maxBlk x nFreq
if cafCfg.useSingle
    % exp() is computed in double above, then stored as single
    cafCfg.dopTable = single(cafCfg.dopTable);
end
