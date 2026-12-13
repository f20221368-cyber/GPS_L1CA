function det = saveDetectionData(trkResults, navSolutions, eph, settings)
%saveDetectionData saves the raw quantities needed for Wang et al.'s 27
%detection features (Table IV) so that python/pdm_features.py can build the
%detection vector vd and the PDM (Probability Density Map).
%
%det = saveDetectionData(trkResults, navSolutions, eph, settings)
%
%   Inputs:
%       trkResults   - tracking results (tracking_o.m / tracking_par.m)
%       navSolutions - output of postNavigation.m ([] if no position fix)
%       eph          - ephemerides from postNavigation.m
%       settings     - receiver settings (uses settings.DET.saveFile)
%   Output:
%       det          - the saved structure (also written to the .mat file)
%
%Only the raw ingredients are saved here. The features themselves (moving
%averages, CMC, deviations, ...) are computed in Python, so their
%definitions can be changed without re-running the receiver.
%
%Saved structure det (one element, every field a plain matrix, so Python
%can read it with h5py without following references):
%
%  Tracking, one row per active channel, one column per 1-ms loop:
%    PRN            1 x nCh
%    absoluteSample nCh x nMs   sample index of each loop (links to CAFIndex)
%    carrFreq       nCh x nMs   [Hz]  carrier NCO frequency (Doppler = carrFreq - IF)
%    codeFreq       nCh x nMs   [Hz]  code NCO frequency
%    I_E I_P I_L    nCh x nMs   prompt/early/late in-phase correlations
%    Q_E Q_P Q_L    nCh x nMs   ... quadrature correlations
%    dllDiscr       nCh x nMs   [chips] code phase difference  (Wang v2)
%    pllDiscr       nCh x nMs   [cycles] carrier phase difference (Wang v1)
%    remCarrPhase   nCh x nMs   [cycles] carrier phase left at the end of a loop
%    CNo            nCh x nCNo  [dB-Hz] C/N0 (VSM method)              (Wang v18)
%    CNoIndex       nCh x nCNo  loop number of each C/N0 value
%
%  Navigation, one column per position fix (settings.navSolPeriod):
%    measSample     1 x nFix    IF sample index of the fix
%    rxPos          3 x nFix    [m] receiver ECEF position (NaN = no fix)
%    rxClk          1 x nFix    [m] receiver clock bias
%    rawP           nCh x nFix  [m] raw pseudorange
%    satClkCorr     nCh x nFix  [s] satellite clock correction
%    satClkDrift    nCh x nFix  [s/s] satellite clock drift
%    satPos         nCh x 3 x nFix [m]   satellite ECEF position (Earth rotation corrected)
%    satVel         nCh x 3 x nFix [m/s] satellite ECEF velocity
%    el, az         nCh x nFix  [deg]
%    trop           nCh x nFix  [m] tropospheric delay (as leastSquarePos.m)
%    geoRange       nCh x nFix  [m] |satPos - rxPos|
%    prResidual     nCh x nFix  [m] rawP + satClkCorr*c - rxClk - geoRange - trop
%                                   (Wang v25, pseudo-range residual)

nMsField = {'absoluteSample', 'carrFreq', 'codeFreq', ...
            'I_E', 'I_P', 'I_L', 'Q_E', 'Q_P', 'Q_L', ...
            'dllDiscr', 'pllDiscr', 'remCarrPhase'};
% Correlations and discriminators are saved in single (half the file
% size); sample indices and NCO frequencies stay double, because the
% carrier phase is integrated from carrFreq in Python.
singleField = {'I_E', 'I_P', 'I_L', 'Q_E', 'Q_P', 'Q_L', ...
               'dllDiscr', 'pllDiscr'};

%% Tracking part =============================================================
active = find([trkResults.status] ~= '-');
nCh    = numel(active);
det.PRN = [trkResults(active).PRN];
for f = 1:numel(nMsField)
    name = nMsField{f};
    M = zeros(nCh, numel(trkResults(active(1)).(name)));
    for c = 1:nCh
        M(c, :) = trkResults(active(c)).(name);
    end
    if ismember(name, singleField)
        M = single(M);
    end
    det.(name) = M;
end
nCNo = numel(trkResults(active(1)).CNo.VSMValue);
det.CNo      = zeros(nCh, nCNo);
det.CNoIndex = zeros(nCh, nCNo);
for c = 1:nCh
    det.CNo(c, :)      = trkResults(active(c)).CNo.VSMValue;
    det.CNoIndex(c, :) = trkResults(active(c)).CNo.VSMIndex;
end

%% Navigation part ===========================================================
det.hasNav = ~isempty(navSolutions) && isfield(navSolutions, 'X');
if det.hasNav
    nFix = numel(navSolutions.X);
    det.measSample  = navSolutions.currMeasSample(:).';
    if numel(det.measSample) < nFix            % last fixes may have no sample
        det.measSample(end+1:nFix) = NaN;
    end
    det.rxPos       = [navSolutions.X; navSolutions.Y; navSolutions.Z];
    det.rxClk       = navSolutions.dt;
    det.rawP        = navSolutions.rawP(active, :);
    det.satClkCorr  = navSolutions.satClkCorr(active, :);
    det.el          = navSolutions.el(active, :);
    det.az          = navSolutions.az(active, :);
    txTime          = navSolutions.transmitTime(active, :);

    det.satClkDrift = NaN(nCh, nFix);
    det.satPos      = NaN(nCh, 3, nFix);
    det.satVel      = NaN(nCh, 3, nFix);
    det.trop        = NaN(nCh, nFix);
    det.geoRange    = NaN(nCh, nFix);
    det.prResidual  = NaN(nCh, nFix);
    dtr = pi/180;
    h   = 0.5;                          % [s] half step for the velocity
    for n = 1:nFix
        ok = find(~isnan(txTime(:, n)) & txTime(:, n) ~= 0).';
        if isempty(ok) || any(isnan(det.rxPos(:, n)))
            continue
        end
        prn = det.PRN(ok);
        t   = txTime(ok, n).';
        [P0, ~]  = satpos(t,     prn, eph);
        [Pp, cp] = satpos(t + h, prn, eph);
        [Pm, cm] = satpos(t - h, prn, eph);
        rx = det.rxPos(:, n);
        for k = 1:numel(ok)
            c = ok(k);
            % Earth rotation during the travel time, as leastSquarePos.m
            tt   = norm(P0(:, k) - rx) / settings.c;
            Prot = e_r_corr(tt, P0(:, k));
            det.satPos(c, :, n)  = Prot;
            det.satVel(c, :, n)  = (Pp(:, k) - Pm(:, k)).' / (2*h);
            det.satClkDrift(c, n) = (cp(k) - cm(k)) / (2*h);
            det.geoRange(c, n)   = norm(Prot - rx);
            if settings.useTropCorr == 1 && ~isnan(det.el(c, n))
                det.trop(c, n) = tropo(sin(det.el(c, n) * dtr), ...
                                       0.0, 1013.0, 293.0, 50.0, 0.0, 0.0, 0.0);
            else
                det.trop(c, n) = 0;
            end
            det.prResidual(c, n) = det.rawP(c, n) + det.satClkCorr(c, n)*settings.c ...
                                   - det.rxClk(n) - det.geoRange(c, n) - det.trop(c, n);
        end
    end
else
    warning(['saveDetectionData: no navigation solution (fewer than 4 ' ...
             'satellites?). Observation/position features v19-v27 ' ...
             'will be missing.']);
end

save(settings.DET.saveFile, 'det', 'settings', '-v7.3');
fprintf('   Detection data saved to %s (%d channel(s), PRN %s)\n', ...
        settings.DET.saveFile, nCh, num2str(det.PRN));
end
