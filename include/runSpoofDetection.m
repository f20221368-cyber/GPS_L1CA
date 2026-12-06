function spoof = runSpoofDetection(cafFile, settings)
%RUNSPOOFDETECTION Run the trained SNN spoofing detector on a saved CAF file.
%
%   spoof = runSpoofDetection(cafFile, settings)
%
%   Calls python/detect.py in the conda environment settings.SNN.envDir with
%   the trained model settings.SNN.runDir, loads its result, prints the
%   spoofing alarm of every satellite and plots score, threshold and CUSUM.
%
%   Called by postProcessing right after the CAFs are saved when
%   settings.SNN.enable = 1. It also works alone on an existing CAF file:
%       settings = initSettings();
%       spoof = runSpoofDetection('cafResults_ds4_PRN23.mat', settings);
%
%   settings.SNN.score: 'mse' (default, reconstruction error, Wang et al. eq. 16)
%                       or 'ssim' (1 - SSIM, our comparison only, not Wang)
%   settings.SNN.stage2Score (only when runDir is a stage-2 model):
%                       'combined' (default, Wang eq. 15), 'mean' (reconstruction
%                       error of the stage-2 model only) or 'lat' (latent only)
%
%   spoof.channels{k} : PRN, t [s], score, ssim, mse, threshold, flagged (0/1), cusum,
%                       alarm (0/1, stays on once raised), alarm_time [s]
%                       (NaN = no alarm), calib_end [s]
%   spoof.any_alarm   : 1 if any satellite raised a spoofing alarm

rootDir = fileparts(fileparts(mfilename('fullpath')));   % GPS_L1CA folder
envDir  = settings.SNN.envDir;
python  = fullfile(envDir, 'python.exe');
script  = fullfile(rootDir, 'python', 'detect.py');
runDir  = fullfile(rootDir, settings.SNN.runDir);

% Absolute path of the CAF file and of the result file next to it
cafPath = char(cafFile);
if ~isfile(cafPath)
    error('CAF file not found: %s', cafPath);
end
[p, n] = fileparts(cafPath);
if isempty(p)
    p = pwd;
end
cafPath = fullfile(p, [n '.mat']);
outFile = fullfile(p, [n '_spoof.mat']);
if ~isfile(python)
    error('Python not found: %s (check settings.SNN.envDir)', python);
end

% Do what "conda activate" does: put the environment's DLL folders first on
% the PATH. KMP_DUPLICATE_LIB_OK avoids the OpenMP "Error #15" crash.
oldPath = getenv('PATH');
restorePath = onCleanup(@() setenv('PATH', oldPath));
setenv('PATH', strjoin({envDir, fullfile(envDir, 'Library', 'mingw-w64', 'bin'), ...
                        fullfile(envDir, 'Library', 'usr', 'bin'), ...
                        fullfile(envDir, 'Library', 'bin'), ...
                        fullfile(envDir, 'Scripts'), oldPath}, ';'));
setenv('KMP_DUPLICATE_LIB_OK', 'TRUE');

% Spoofing score: 'mse' (Wang et al. eq. 16, default) or 'ssim' (comparison only)
scoreType = 'mse';
if isfield(settings.SNN, 'score')
    scoreType = settings.SNN.score;
end

% Score of a stage-2 model: 'combined' (Wang eq. 15), 'mean' or 'lat'
stage2Score = 'combined';
if isfield(settings.SNN, 'stage2Score')
    stage2Score = settings.SNN.stage2Score;
end

% The command starts with "cd" (not a quote), so cmd.exe keeps all quotes.
cmd = sprintf(['cd /d "%s" && "%s" "%s" --run "%s" --caf "%s" --out "%s" --score %s ' ...
               '--baseline %s --stage2-score %s'], ...
              fullfile(rootDir, 'python'), python, script, runDir, cafPath, outFile, ...
              scoreType, settings.SNN.baseline, stage2Score);
disp('   Running the SNN spoofing detector (a few minutes on the CPU)...');
status = system(cmd, '-echo');
if status ~= 0
    error('SNN spoofing detector failed (exit code %d), see the output above.', status);
end
spoof = load(outFile);

%% Report ==================================================================
disp('   ===================== SNN spoofing detector =====================');
for k = 1:numel(spoof.channels)
    ch = spoof.channels{k};
    if isnan(ch.alarm_time)
        fprintf('   PRN %2d: no spoofing detected\n', ch.PRN);
    else
        fprintf('   PRN %2d: SPOOFING DETECTED at t = %.1f s\n', ch.PRN, ch.alarm_time);
    end
end
if spoof.any_alarm
    disp('   >>> SPOOFING ALARM: position/time solution must not be trusted <<<');
else
    disp('   No spoofing alarm.');
end
disp('   =================================================================');

%% Plot ====================================================================
for k = 1:numel(spoof.channels)
    ch = spoof.channels{k};
    figure('Name', sprintf('SNN spoofing detector, PRN %d', ch.PRN));

    subplot(2, 1, 1);
    semilogy(ch.t, ch.score, 'b'); hold on;
    plot(ch.t([1 end]), [1 1] * ch.threshold, 'r', 'LineWidth', 1.2);
    yl = ylim;
    plot([1 1] * ch.calib_end, yl, 'k:');
    if ~isnan(ch.alarm_time)
        plot([1 1] * ch.alarm_time, yl, 'm', 'LineWidth', 1.5);
        legend('score', 'threshold', 'end of start-up', 'spoofing alarm', 'Location', 'best');
    else
        legend('score', 'threshold', 'end of start-up', 'Location', 'best');
    end
    grid on;
    if strcmp(scoreType, 'ssim')
        ylabel('1 - SSIM');
        title(sprintf('PRN %d: shape difference between CAF and SNN reconstruction', ch.PRN));
    else
        ylabel('squared error');
        title(sprintf('PRN %d: reconstruction error of the SNN', ch.PRN));
    end

    subplot(2, 1, 2);
    plot(ch.t, ch.cusum, 'b'); hold on;
    plot(ch.t([1 end]), [20 20], 'r:');
    if ~isnan(ch.alarm_time)
        plot([1 1] * ch.alarm_time, ylim, 'm', 'LineWidth', 1.5);
    end
    ylim([0 100]);
    grid on; xlabel('time in the recording [s]'); ylabel('CUSUM (std units)');
    title('CUSUM of the score (alarm when it crosses the red line)');
end
end
