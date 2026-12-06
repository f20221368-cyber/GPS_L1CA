%PARALLELTRACKINGTEST Check that parallel tracking (tracking_par.m) gives the
%same results as normal tracking (tracking_o.m), and how much faster it is.
%
%   Run it from the GPS_L1CA folder:   parallelTrackingTest
%
%   Runs the receiver three times on 5 s of ds7 with PRN 23 and PRN 13:
%     A_normal            normal tracking (tracking_o.m)
%     B1_parallel_first   parallel tracking, first run (includes starting
%                         the parallel workers)
%     B2_parallel_second  parallel tracking again (workers already running)
%   and compares A_normal with B2_parallel_second.
%
%   initSettings.m is NOT changed: the test settings are set below, on top of
%   initSettings(). It does not call init.m, because init.m starts with
%   "clear all". Everything printed is also written to
%   parallelTrackingTest_log.txt; the tracking results are saved in
%   parallelTrackingTest_results.mat.

addpath include
addpath Common
close all

pttLog = 'parallelTrackingTest_log.txt';
diary off
if isfile(pttLog)
    delete(pttLog);
end
diary(pttLog)
fprintf('Parallel tracking test started %s\n', char(datetime('now')));

%% Test settings ==============================================================
pttBase = initSettings();
pttBase.fileName         = "D:\Spoodifn texbat files\ds7.bin";
pttBase.msToProcess      = 5000;        % 5 s of data
pttBase.numberOfChannels = 2;
pttBase.acqSatelliteList = [23 13];
pttBase.CAF.enable       = 1;
pttBase.CAF.PRNList      = [23 13];
pttBase.SNN.enable       = 0;           % no spoofing detector in this test
pttBase.plotTracking     = 0;
pttBase.plotNavigation   = 0;
pttBase.plotAcquisition  = 0;
if ~isfile(pttBase.fileName)
    diary off
    error('Data file not found: %s (change pttBase.fileName)', pttBase.fileName);
end

%% Run the receiver three times ===============================================
pttRuns = {'A_normal', 0; 'B1_parallel_first', 1; 'B2_parallel_second', 1};
pttTime = zeros(1, size(pttRuns, 1));
pttResult = struct();
for pttR = 1:size(pttRuns, 1)
    fprintf('\n================ Run %s ================\n', pttRuns{pttR, 1});
    settings = pttBase;
    settings.parallelTracking = pttRuns{pttR, 2};
    settings.CAF.saveFile = sprintf('cafResults_parTest_%s.mat', pttRuns{pttR, 1});
    clear acqResults trkResults channel navResults
    pttT0 = tic;
    postProcessing
    pttTime(pttR) = toc(pttT0);
    pttResult.(pttRuns{pttR, 1}) = trkResults;
    close all
end

%% Compare normal (A) with parallel (B2) =====================================
pttA = pttResult.A_normal;
pttB = pttResult.B2_parallel_second;
fprintf('\n================ Comparison A_normal vs B2_parallel_second ================\n');
pttOK = true;
for pttC = 1:numel(pttA)
    samePRN = isequal(pttA(pttC).PRN, pttB(pttC).PRN);
    sameSmp = isequal(pttA(pttC).absoluteSample, pttB(pttC).absoluteSample);
    relIP   = max(abs(pttA(pttC).I_P - pttB(pttC).I_P)) / max(abs(pttA(pttC).I_P));
    relCAF  = NaN;
    if ~isempty(pttA(pttC).CAF) && isequal(size(pttA(pttC).CAF), size(pttB(pttC).CAF))
        d = abs(double(pttA(pttC).CAF(:)) - double(pttB(pttC).CAF(:)));
        relCAF = max(d) / max(abs(double(pttA(pttC).CAF(:))));
    end
    fprintf('Channel %d: PRN %d vs %d (same: %d), status %s vs %s\n', pttC, ...
            pttA(pttC).PRN, pttB(pttC).PRN, samePRN, pttA(pttC).status, pttB(pttC).status);
    fprintf('  absoluteSample identical : %d\n', sameSmp);
    fprintf('  I_P relative difference  : %g\n', relIP);
    fprintf('  CAF relative difference  : %g\n', relCAF);
    pttOK = pttOK && samePRN && sameSmp && relIP < 1e-6 && ~(relCAF >= 1e-5);
end
fprintf('\nElapsed time (whole receiver run incl. acquisition):\n');
for pttR = 1:size(pttRuns, 1)
    fprintf('  %-20s %7.1f s\n', pttRuns{pttR, 1}, pttTime(pttR));
end
fprintf('  speed-up A / B2: %.2fx\n', pttTime(1) / pttTime(3));
if pttOK
    fprintf('\nRESULT: PASS - parallel tracking gives the same results.\n');
else
    fprintf('\nRESULT: CHECK - differences found, see above.\n');
end

save('parallelTrackingTest_results.mat', 'pttResult', 'pttTime', 'pttRuns', '-v7.3');
fprintf('Finished %s\n', char(datetime('now')));
diary off
