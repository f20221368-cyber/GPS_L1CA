%COMPARESCORES Run every detector variant on every saved CAF file and print
%one table of the results.
%
%   Run it from the GPS_L1CA folder:   compareScores
%
%   For every CAF file in "files" and every variant in "variants" it calls
%   runSpoofDetection, moves the result to compare_results\<caf>_<variant>.mat
%   and saves the plot there as a .png. A result that already exists is not
%   computed again, so you can stop the script (Ctrl+C) and start it again
%   later: it continues where it stopped. To redo a result, delete its .mat.
%   At the end it prints one table and saves it as compare_results\summary.csv.
%
%   No tracking is done here: it only uses CAF files that already exist.
%   It closes all open figures.

clear; close all;
addpath('include');

%% CAF files to test ======================================================
% file name, attack start in the recording [s]
% (NaN = clean recording: every alarm is a false alarm)
files = {
    'cafResults_cleanStatic_PRN13_demo_SSIM.mat', NaN
    'cafResults_ds4_PRN23_demo.mat',              100
    'cafResults_ds7_PRN23_demo_SSIM.mat',         110
    'cafResults_ds7_PRN13_demo_SSIM.mat',         110
    'cafResults_ds7_PRN10_demo_SSIM.mat',         110
};

%% Detector variants ======================================================
% name, trained model folder, score, stage-2 score (used only by stage 2)
stage1 = fullfile('python', 'runs', 'stage1_results_none_maxpool', 'run');
stage2 = fullfile('python', 'runs', 'stage2_bn_results', 'run');
variants = {
    's1_mse',  stage1, 'mse',  'mean'     % stage 1, reconstruction error (Wang)
    's1_ssim', stage1, 'ssim', 'mean'     % stage 1, 1 - SSIM
    's2_mse',  stage2, 'mse',  'mean'     % stage 2, reconstruction error only
};

outDir = 'compare_results';
if ~isfolder(outDir)
    mkdir(outDir);
end

settings = initSettings();
settings.SNN.baseline = 'training';

%% Run all combinations ===================================================
rows = {};
for f = 1:size(files, 1)
    cafFile     = files{f, 1};
    attackStart = files{f, 2};
    [~, cafName] = fileparts(cafFile);
    if ~isfile(cafFile)
        fprintf('\n>>> %s not found, skipped\n', cafFile);
        continue;
    end

    for v = 1:size(variants, 1)
        name    = variants{v, 1};
        resFile = fullfile(outDir, [cafName '_' name '.mat']);

        % Run the detector only if this result does not exist yet
        if ~isfile(resFile)
            fprintf('\n>>> %s with %s\n', cafFile, name);
            settings.SNN.runDir      = variants{v, 2};
            settings.SNN.score       = variants{v, 3};
            settings.SNN.stage2Score = variants{v, 4};
            runSpoofDetection(cafFile, settings);
            movefile([cafName '_spoof.mat'], resFile);

            % Save the plot(s) and close them
            figs = findall(0, 'Type', 'figure');
            for k = 1:numel(figs)
                saveas(figs(k), fullfile(outDir, ...
                       sprintf('%s_%s_%d.png', cafName, name, k)));
            end
            close all;
        end

        % One table row per satellite in the result
        res = load(resFile);
        for c = 1:numel(res.channels)
            ch    = res.channels{c};
            alarm = ch.alarm_time;

            if isnan(attackStart)                 % clean recording
                if isnan(alarm)
                    verdict = 'ok, no alarm';
                else
                    verdict = 'FALSE ALARM';
                end
            else                                  % spoofed recording
                if isnan(alarm)
                    verdict = 'missed';
                elseif alarm < attackStart
                    verdict = 'FALSE ALARM (before attack)';
                else
                    verdict = sprintf('detected, %.1f s after attack start', ...
                                      alarm - attackStart);
                end
            end

            % CAFs above the threshold after the start-up and before the alarm
            mask = ch.t >= ch.calib_end;
            if ~isnan(alarm)
                mask = mask & ch.t < alarm;
            end
            flaggedPct = 100 * mean(double(ch.flagged(mask)));

            rows(end+1, :) = {cafName, double(ch.PRN), name, alarm, ...
                              flaggedPct, verdict}; %#ok<SAGROW>
        end
    end
end

%% Summary table ==========================================================
T = cell2table(rows, 'VariableNames', ...
    {'file', 'PRN', 'variant', 'alarm_s', 'flagged_pct', 'verdict'});
disp(' ');
disp('=========================== Summary ===========================');
disp(T);
writetable(T, fullfile(outDir, 'summary.csv'));
fprintf('Table saved to %s\n', fullfile(outDir, 'summary.csv'));
