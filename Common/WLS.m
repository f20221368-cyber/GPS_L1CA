function [pos, el, az, dop, wdop] = WLS(satpos, obs, settings,TOW, eph)
%Function calculates the Weighted Least Square Solution.
%
%[pos, el, az, dop] = WLS(satpos, obs, settings);
%
%   Inputs:
%       satpos      - Satellites positions (in ECEF system: [X; Y; Z;] -
%                   one column per satellite)
%       obs         - Observations - the pseudorange measurements to each
%                   satellite:
%                   (e.g. [20000000 21000000 .... .... .... .... ....])
%       settings    - receiver settings
%       W           - Weight matrix (optional, if not provided, computed from URA and parameters)
%       TOW         - Time of Week
%       eph         - Ephemeris data including URA index for each satellite
%
%   Outputs:
%       pos         - receiver position and receiver clock error
%                   (in ECEF system: [X, Y, Z, dt])
%       el          - Satellites elevation angles (degrees)
%       az          - Satellites azimuth angles (degrees)
%       dop         - Dilutions Of Precision ([GDOP PDOP HDOP VDOP TDOP])

%--------------------------------------------------------------------------
%                           SoftGNSS v3.0
%--------------------------------------------------------------------------
%Based on Kai Borre
%Copyright (c) by Kai Borre
%Updated by Darius Plausinaitis, Peter Rinder and Nicolaj Bertelsen
%
% CVS record:
% $Id: WLS.m,v 1.1.2.12 2006/08/22 13:45:59 dpl Exp $
%==========================================================================

%=== Initialization =======================================================
nmbOfIterations = 7;

% Compute weight matrix W if not provided

nmbOfSatellites = size(satpos, 2);
W = zeros(nmbOfSatellites, nmbOfSatellites);
% Default parameters
F_s = 1; % Satellite system error factor for GPS/Galileo
R_p = 100; % Code/carrier-phase error ratio
a_sigma = 0.003; % Carrier-phase error factor a
b_sigma = 0.003; % Carrier-phase error factor b
sigma_bias = 0.3; % Default code bias error (m)

% Initial elevation angles and corrections
el = zeros(1, nmbOfSatellites);
trop = zeros(1, nmbOfSatellites);
IONOcorr = zeros(1, nmbOfSatellites);

for i = 1:nmbOfSatellites
    uraIndex = eph(i); % Assume URA index is in eph structure
    uraMeters = [2.40, 3.40, 4.85, 6.85, 9.65, 13.65, 24.00, 48.00, 96.00, 192.00, ...
                 384.00, 768.00, 1536.00, 3072.00, 6144.00]; % URA values in meters
    if uraIndex >= 0 && uraIndex <= 15
        sigma_block_s = uraMeters(uraIndex + 1); % URA as broadcast ephemeris and clock error
    else
        sigma_block_s = 6144.00; % Default to max URA if index invalid
    end
    
    % Initial estimate of elevation angle
    Rot_X = satpos(:, i);
    [~, el(i), ~] = topocent(zeros(3, 1), Rot_X);
    
    % Initial tropospheric correction
    if settings.useTropCorr == 1
        trop(i) = tropo(sin(el(i) * pi/180), 0.0, 1013.0, 293.0, 50.0, 0.0, 0.0, 0.0);
    else
        trop(i) = 0;
    end
    
    % Initial ionospheric correction
    if settings.IONO.iflag == 1
        Alpha = [0.1118E-07, -0.7451E-08, -0.5961E-07, 0.1192E-06]';
        Beta = [0.1167E+06, -0.2294E+06, -0.1311E+06, 0.1049E+07]';
        IONOcorr(i) = Error_Ionospheric_Klobuchar(zeros(3, 1)', Rot_X', Alpha, Beta, TOW) * settings.c;
    else
        IONOcorr(i) = 0;
    end
    
    % Compute sigma_s^2 using calculated trop and IONOcorr
    sigma_s_sq = F_s^2 * R_p * (a_sigma^2 + (b_sigma^2 / sin(el(i) * pi/180)^2)) + ...
                 sigma_block_s^2 + (trop(i) + IONOcorr(i))^2 + sigma_bias^2;
    W(i,i) = 1 / sigma_s_sq; % Weight is inverse of variance
end


invW = inv(W); % Inverse of weight matrix

dtr     = pi/180;
pos     = zeros(4, 1);
X       = satpos;
nmbOfSatellites = size(satpos, 2);

H       = zeros(nmbOfSatellites, 4);
omc     = zeros(nmbOfSatellites, 1);
az      = zeros(1, nmbOfSatellites);

if isfield(eph, 'for_IONO') && eph.for_IONO.iflag == 1
    Alpha = [0.1118E-07, -0.7451E-08, -0.5961E-07, 0.1192E-06]';
    Beta = [0.1167E+06, -0.2294E+06, -0.1311E+06, 0.1049E+07]';
end

%=== Iteratively find receiver position ===================================
for iter = 1:nmbOfIterations
    
    for i = 1:nmbOfSatellites
        if iter == 1
            Rot_X = X(:, i);
            trop(i) = 2; % Initial trop value
            IONOcorr(i) = 0;
        else
            rho2 = (X(1, i) - pos(1))^2 + (X(2, i) - pos(2))^2 + ...
                (X(3, i) - pos(3))^2;
            traveltime = sqrt(rho2) / settings.c;
            
            Rot_X = e_r_corr(traveltime, X(:, i));
            
            [az(i), el(i), dist] = topocent(pos(1:3, :), Rot_X - pos(1:3, :));
            
            if settings.useTropCorr == 1
                trop(i) = tropo(sin(el(i) * dtr), 0.0, 1013.0, 293.0, 50.0, 0.0, 0.0, 0.0);
            else
                trop(i) = 0;
            end
            
            if settings.IONO.iflag == 1
                IONOcorr(i) = Error_Ionospheric_Klobuchar(pos(1:3)', Rot_X', Alpha, Beta, TOW) * settings.c;
            else
                IONOcorr(i) = 0;
            end
        end
        
        omc(i) = (obs(i) - norm(Rot_X - pos(1:3), 'fro') - pos(4) - trop(i) - IONOcorr(i));
        
        H(i, :) = [(-(Rot_X(1) - pos(1))) / obs(i) ...
            (-(Rot_X(2) - pos(2))) / obs(i) ...
            (-(Rot_X(3) - pos(3))) / obs(i) ...
            1];
    end
    
    if rank(H) ~= 4
        pos = zeros(1, 4);
        return
    end
    
    % Update weight matrix with current trop and IONOcorr values
    for i = 1:nmbOfSatellites
        uraIndex = eph(i);
        uraMeters = [2.40, 3.40, 4.85, 6.85, 9.65, 13.65, 24.00, 48.00, 96.00, 192.00, ...
                     384.00, 768.00, 1536.00, 3072.00, 6144.00];
        if uraIndex >= 0 && uraIndex <= 15
            sigma_block_s = uraMeters(uraIndex + 1);
        else
            sigma_block_s = 6144.00;
        end
        sigma_s_sq = F_s^2 * R_p * (a_sigma^2 + (b_sigma^2 / sin(el(i) * pi/180)^2)) + ...
                     sigma_block_s^2 + (trop(i) + IONOcorr(i))^2 + sigma_bias^2;
        W(i,i) = 1 / sigma_s_sq;
    end
    invW = inv(W);
    
    x = (H' * invW * H)^(-1) * H' * invW * omc;
    pos = pos + x;
    
end

pos = pos';

%=== Calculate Dilution Of Precision ======================================
if nargout >= 4
    dop = zeros(1, 5);
    Q = inv(H' * H);
    dop(1) = sqrt(trace(Q));                       % GDOP
    dop(2) = sqrt(Q(1,1) + Q(2,2) + Q(3,3));       % PDOP
    dop(3) = sqrt(Q(1,1) + Q(2,2));                % HDOP
    dop(4) = sqrt(Q(3,3));                         % VDOP
    dop(5) = sqrt(Q(4,4));                         % TDOP
    
    wdop = zeros(1, 5);
    Q = inv(H' * invW * H);
    wdop(1) = sqrt(trace(Q));                      % WGDOP
    wdop(2) = sqrt(Q(1,1) + Q(2,2) + Q(3,3));      % WPDOP
    wdop(3) = sqrt(Q(1,1) + Q(2,2));               % WHDOP
    wdop(4) = sqrt(Q(3,3));                        % WVDOP
    wdop(5) = sqrt(Q(4,4));                        % WTDOP
end

end

















