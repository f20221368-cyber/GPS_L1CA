function settings = initSettings()
%Functions initializes and saves settings. Settings can be edited inside of
%the function, updated from the command line or updated using a dedicated
%GUI - "setSettings".  
%
%All settings are described inside function code.
%
%settings = initSettings()
%
%   Inputs: none
%
%   Outputs:
%       settings     - Receiver settings (a structure). 

%--------------------------------------------------------------------------
%                         CU Multi-GNSS SDR  
% (C) Updated by Yafeng Li, Nagaraj C. Shivaramaiah and Dennis M. Akos
% Based on the original work by Darius Plausinaitis,Peter Rinder, 
% Nicolaj Bertelsen and Dennis M. Akos
%--------------------------------------------------------------------------

%This program is free software; you can redistribute it and/or
%modify it under the terms of the GNU General Public License
%as published by the Free Software Foundation; either version 2
%of the License, or (at your option) any later version.
%
%This program is distributed in the hope that it will be useful,
%but WITHOUT ANY WARRANTY; without even the implied warranty of
%MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
%GNU General Public License for more details.
%
%You should have received a copy of the GNU General Public License
%along with this program; if not, write to the Free Software
%Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301,
%USA.
%--------------------------------------------------------------------------

% CVS record:
% $Id: initSettings.m,v 1.9.2.31 2006/08/18 11:41:57 dpl Exp $

%% Processing settings ====================================================
% Number of milliseconds to be processed used 36000 + any transients (see
% below - in Nav parameters) to ensure nav subframes are provided
settings.msToProcess        = 440000;        %[ms]

% Number of channels to be used for signal processing
settings.numberOfChannels   = 8;

% Move the starting point of processing. Can be used to start the signal
% processing at any point in the data record (e.g. for long records). fseek
% function is used to move the file read point, therefore advance is byte
% based only. 
settings.skipNumberOfBytes     = 2e6;

%% Raw signal file name and other parameter ===============================
% This is a "default" name of the data file (signal record) to be used in
% the post-processing mode
settings.fileName       = "D:\Spoodifn texbat files\cleanDynamic.bin";
% settings.fileName           = 'C:\Users\Arya\Downloads\bt_driver\capture_17_04_24_1.dat';
% Data type used to store one sample
settings.dataType           = 'int16';

% File Types
%1 - 8 bit real samples S0,S1,S2,...
%2 - 8 bit I/Q samples I0,Q0,I1,Q1,I2,Q2,...                      
settings.fileType           = 2;

% Intermediate, sampling and code frequencies
settings.IF                 = 0e3;     % [Hz]
settings.samplingFreq       =25e6;        % [Hz]
settings.codeFreqBasis      = 1.023e6;     % [Hz]

% Define number of chips in a code period
settings.codeLength         = 1023.;

%% Acquisition settings ===================================================
% Skips acquisition in the script postProcessing.m if set to 1
settings.skipAcquisition    = 0;
% List of satellites to look for. Some satellites can be excluded to speed
% up acquisition
settings.acqSatelliteList   = [1:32];         %[PRN numbers]
% Band around IF to search for satellite signal. Depends on max Doppler.
% It is single sideband, so the whole search band is tiwce of it.
settings.acqSearchBand      = 5000;           %[Hz]
% Non-coherent integration times after 1ms coherent integration
settings.acqNonCohTime      = 10;                %[ms]
% Threshold for the signal presence decision rule
settings.acqThreshold       = 4;
% Frequency search step for coarse acquisition
settings.acqSearchStep      = 500;               % [Hz]
% Sampling rate threshold for downsampling 
settings.resamplingThreshold    = 0e6;            % [Hz]
% Enable/dissable use of downsampling for acquisition
settings.resamplingflag         = 0;              % 0 - Off
                                                  % 1 - On
                                                  settings.CDR_enable = 1;
settings.CNS_enable = 1;
settings.CDR_compressionRatio = 0.1;
settings.numberOfFreqBins = round(settings.acqSearchBand * 2 / settings.acqSearchStep) + 1;
settings.noiseSuppressionEnable = true;
settings.adaptiveThreshold = true;

%% Tracking loops settings ================================================
% Code tracking loop parameters
settings.dllDampingRatio         = 0.7;
settings.dllNoiseBandwidth       = 1.5; %(default value in gnss sdr is 2)  %[Hz]
settings.dllCorrelatorSpacing    = 0.5;     %[chips]

% Carrier tracking loop parameters
settings.pllDampingRatio         = 0.7;
settings.pllNoiseBandwidth       = 20;      %[Hz]  %(default value in gnss sdr is 20)
% Integration time for DLL and PLL
settings.intTime                 = 0.001;      %[s]
%% Navigation solution settings ===========================================

% Period for calculating pseudoranges and position
settings.navSolPeriod       = 100;          %[ms]

% Elevation mask to exclude signals from satellites at low elevation
settings.elevationMask      = 10;           %[degrees 0 - 90]
% Enable/dissable use of tropospheric correction
settings.useTropCorr        = 1;            % 0 - Off
                                            % 1 - On

% True position of the antenna in UTM system (if known). Otherwise enter
% all NaN's and mean position will be used as a reference .
settings.truePosition.E     = nan;
settings.truePosition.N     = nan;
settings.truePosition.U     = nan;

%% Plot settings ==========================================================
% Enable/disable plotting of the tracking results for each channel
settings.plotTracking       = 0;            % 0 - Off; 1 - On
settings.plotAcquisition = 0;
settings.plotNavigation = 0;
%% Constants ==============================================================
settings.c                  = 299792458;    % The speed of light, [m/s]
settings.startOffset        = 68.802;       %[ms] Initial sign. travel time

%% CNo Settings============================================================
% Accumulation interval in Tracking (in Sec)
settings.CNo.accTime=0.001;
% Accumulation interval for computing VSM C/No (in ms)
settings.CNo.VSMinterval = 40;

%% CAF (Cross Ambiguity Function) settings ===============================
% CAF = correlation power on a code-delay x Doppler grid centred on the
% tracking point. Input for the SNN spoofing detector (SpoofSpike).
settings.CAF.enable      = 1;       % 0 - Off; 1 - compute CAFs during tracking
settings.CAF.PRNList     = 15;      % PRNs to compute CAFs for ([] = all tracked)
settings.CAF.codeSpan    = 3;       % [chips] grid covers +-codeSpan
settings.CAF.codeStep    = 0.1;     % [chips]
settings.CAF.dopplerSpan = 3000;    % [Hz]    grid covers +-dopplerSpan
settings.CAF.dopplerStep = 100;     % [Hz]
settings.CAF.nonCohMs    = 10;      % [ms] 1-ms correlations summed per CAF
settings.CAF.decimation  = 5;       % 1 - Off (full rate); D - sum every D samples
                                    % before the CAF correlation (D times faster).
                                    % Use the SAME value for training and testing!
settings.CAF.useSingle   = 1;       % 0 - double precision; 1 - single precision
                                    % for the CAF arrays (faster, less memory;
                                    % tracking and navigation stay in double)
settings.CAF.saveFile    = 'cafResults_cleanDynamic_PRN15_det.mat';

%% SNN spoofing detector (python/detect.py) ==============================
% After tracking, the trained SNN checks the saved CAFs for spoofing
% (include/runSpoofDetection.m). Needs settings.CAF.enable = 1.
settings.SNN.enable   = 0;      % 0 - Off; 1 - run the detector after tracking
settings.SNN.envDir   = 'C:\Users\tejma\anaconda3\envs\snn-spoof-detection';
settings.SNN.runDir   = fullfile('python', 'runs', 'stage1_results_none_maxpool', 'run');
settings.SNN.baseline = 'training'; % 'file' - normal score level from the first 30 s
                                % of this run; 'training' - from training data
settings.SNN.score    = 'ssim';  % 'mse' - reconstruction error (Wang et al. eq. 16);
                                % 'ssim' - 1 - SSIM, our comparison only (not Wang)
settings.SNN.stage2Score = 'mean'; % only for a stage-2 model in runDir: 'combined' -
                                   % Wang eq. 15; 'mean' - its reconstruction error only;
                                   % 'lat' - its latent error only
%% Detection data for the PDM branch (include/saveDetectionData.m) ======
% Saves tracking + navigation quantities for Wang et al.'s 27 detection
% features (python/pdm_features.py). v19-v27 need a position fix, so track
% at least 4 satellites; settings.CAF.PRNList can stay at the target PRN.
settings.DET.enable   = 1;     % 0 - Off; 1 - save after postNavigation
settings.DET.saveFile = 'detResults_cleanDynamic.mat';
% Tip: settings.navSolPeriod = 100 gives 10 fixes/s (Wang used ~10 samples/s)

%% Parallel tracking (include/tracking_par.m) ============================
settings.parallelTracking = 1;   % 0 - channels one after another (tracking_o.m);
                                 % 1 - channels in parallel (Parallel Computing Toolbox)
settings.parallelWorkers  = 0;   % number of workers, 0 - automatic
                                 % (one per channel, at most the CPU cores)
settings.IONO.iflag=1;
