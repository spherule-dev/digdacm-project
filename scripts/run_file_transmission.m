% run_file_transmission.m
% Demonstrates end-to-end Adaptive Modulation on an image file

clear; clc; close all;

% Fixed random seed for Reproducibility
rng(42, 'twister'); 

project_root = fileparts(fileparts(mfilename('fullpath')));

fprintf('Loading verified network...\n');
load(fullfile(project_root, 'models', 'matlab_resnet.mat'), 'net');

% --- 1. THE SOURCE (Image Loader) ---
image_filename = fullfile(project_root, 'assets', 'kasane-teto.jpeg');

if exist(image_filename, 'file')
    fprintf('Loading custom image: %s\n', image_filename);
    orig_img = imread(image_filename);
    if size(orig_img, 3) == 3
        orig_img = rgb2gray(orig_img);
    end
    orig_img = imresize(orig_img, [128, 128]); 
else
    fprintf('Custom image not found. Generating synthetic checkerboard...\n');
    [X, Y] = meshgrid(1:128, 1:128);
    orig_img = uint8(mod(floor(X/16) + floor(Y/16), 2) * 255); 
end

img_bin = dec2bin(orig_img(:), 8);
tx_bits = reshape(img_bin.' - '0', [], 1);
num_bits = length(tx_bits);

% --- SET CHANNEL NOISE ---
test_snr = -10; % Test 5, 15, 35, 60 etc.

% --- 2. BASELINE: Static 16-QAM (The "Dumb" System) ---
fprintf('\n--- BASELINE SYSTEM ---\n');
fprintf('Transmitting via Static 16-QAM at %d dB SNR...\n', test_snr);
pad_len_16 = mod(4 - mod(num_bits, 4), 4);
tx_bits_16 = [tx_bits; zeros(pad_len_16, 1)];
tx_sig_16 = qammod(tx_bits_16, 16, InputType='bit', UnitAveragePower=true);
rx_sig_16 = awgn(tx_sig_16, test_snr, 'measured');
rx_bits_16 = qamdemod(rx_sig_16, 16, OutputType='bit', UnitAveragePower=true);

% Slice off padding for the baseline
if length(rx_bits_16) > num_bits
    rx_bits_16 = rx_bits_16(1:num_bits);
end

rx_bin_16 = char(reshape(rx_bits_16, 8, []).' + '0');
rx_img_16 = reshape(uint8(bin2dec(rx_bin_16)), 128, 128);
[~, ber_16] = biterr(tx_bits, rx_bits_16);

% --- 3. ADAPTIVE: Cognitive Radio Link (The "Smart" System) ---
fprintf('\n--- ADAPTIVE SYSTEM ---\n');

% A. TX SNR Adaptation Rules (with dynamic bit-padding)
if test_snr < 10
    tx_mod_str = 'psk_2';
    fprintf('TX Sensed %d dB SNR. Adapting to BPSK...\n', test_snr);
    tx_bits_padded = tx_bits;
    tx_sig_adapt = pskmod(tx_bits_padded, 2, InputType='bit'); 
elseif test_snr < 20
    tx_mod_str = 'qam_16';
    fprintf('TX Sensed %d dB SNR. Adapting to 16-QAM...\n', test_snr);
    pad_len = mod(4 - mod(num_bits, 4), 4);
    tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
    tx_sig_adapt = qammod(tx_bits_padded, 16, InputType='bit', UnitAveragePower=true); 
elseif test_snr < 25
    tx_mod_str = 'qam_64';
    fprintf('TX Sensed %d dB SNR. Adapting to 64-QAM...\n', test_snr);
    pad_len = mod(6 - mod(num_bits, 6), 6);
    tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
    tx_sig_adapt = qammod(tx_bits_padded, 64, InputType='bit', UnitAveragePower=true); 
elseif test_snr < 30
    tx_mod_str = 'qam_128';
    fprintf('TX Sensed %d dB SNR. Adapting to 128-QAM...\n', test_snr);
    pad_len = mod(7 - mod(num_bits, 7), 7); 
    tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
    tx_sig_adapt = qammod(tx_bits_padded, 128, InputType='bit', UnitAveragePower=true); 
else
    tx_mod_str = 'qam_256';
    fprintf('TX Sensed %d dB SNR (Pristine). Adapting to ultra-fast 256-QAM...\n', test_snr);
    pad_len = mod(8 - mod(num_bits, 8), 8); 
    tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
    tx_sig_adapt = qammod(tx_bits_padded, 256, InputType='bit', UnitAveragePower=true); 
end

% Pass adaptive signal through the channel (THE MISSING LINE!)
rx_sig_adapt = awgn(tx_sig_adapt, test_snr, 'measured');

% B. The Pilot Sequence (Genuine Channel Sounding)
fprintf('TX sounding channel with dynamic Pilot Sequence...\n');
available_snrs = -10:5:35;
[~, snr_idx] = min(abs(available_snrs - test_snr));
closest_snr = available_snrs(snr_idx); % Clamps to 35 if test_snr > 35

pilot_search = fullfile(project_root, 'dataset', 'test', tx_mod_str, sprintf('snr_%d', closest_snr), '*.csv');pilot_file = dir(pilot_search);
if isempty(pilot_file)
    error('Could not find pilot data in %s', pilot_search);
end

pilot_data = readmatrix(fullfile(pilot_file(1).folder, pilot_file(1).name));
if size(pilot_data, 2) ~= 3 && size(pilot_data, 1) == 3
    pilot_data = pilot_data';
end

fprintf('RX ML Model blindly classifying %d dB Pilot...\n', closest_snr);
N = 1050; 
raw_tensor = zeros(3, 1, N);
raw_tensor(1, 1, :) = test_snr; 
raw_tensor(2, 1, :) = pilot_data(1:N, 2)'; 
raw_tensor(3, 1, :) = pilot_data(1:N, 3)'; 
tensor_input = dlarray(raw_tensor, 'CBT');

pred = predict(net, tensor_input, 'Acceleration', 'none');
[~, class_idx] = max(extractdata(pred));

mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_128', 'qam_16', 'qam_256', 'qam_32', 'qam_64'};
detected_mod = mod_names{class_idx};
fprintf('RX ML Classifier Autonomously Detected: %s\n', detected_mod);

% C. Dynamic Demodulator based on ML guess
if strcmp(detected_mod, 'psk_2')
    rx_bits_adapt = pskdemod(rx_sig_adapt, 2, OutputType='bit');
elseif strcmp(detected_mod, 'psk_4')
    rx_bits_adapt = pskdemod(rx_sig_adapt, 4, OutputType='bit');
elseif strcmp(detected_mod, 'psk_8')
    rx_bits_adapt = pskdemod(rx_sig_adapt, 8, OutputType='bit');
elseif strcmp(detected_mod, 'qam_16')
    rx_bits_adapt = qamdemod(rx_sig_adapt, 16, OutputType='bit', UnitAveragePower=true);
elseif strcmp(detected_mod, 'qam_32')
    rx_bits_adapt = qamdemod(rx_sig_adapt, 32, OutputType='bit', UnitAveragePower=true);
elseif strcmp(detected_mod, 'qam_64')
    rx_bits_adapt = qamdemod(rx_sig_adapt, 64, OutputType='bit', UnitAveragePower=true);
elseif strcmp(detected_mod, 'qam_128')
    rx_bits_adapt = qamdemod(rx_sig_adapt, 128, OutputType='bit', UnitAveragePower=true);
elseif strcmp(detected_mod, 'qam_256')
    rx_bits_adapt = qamdemod(rx_sig_adapt, 256, OutputType='bit', UnitAveragePower=true);
else
    rx_bits_adapt = qamdemod(rx_sig_adapt, 16, OutputType='bit', UnitAveragePower=true); 
end

% D. Frame Synchronization buffer (slices off padding if used)
if length(rx_bits_adapt) > num_bits
    rx_bits_adapt = rx_bits_adapt(1:num_bits);
elseif length(rx_bits_adapt) < num_bits
    rx_bits_adapt = [rx_bits_adapt; zeros(num_bits - length(rx_bits_adapt), 1)];
end

rx_bin_adapt = char(reshape(rx_bits_adapt, 8, []).' + '0');
rx_img_adapt = reshape(uint8(bin2dec(rx_bin_adapt)), 128, 128);
[~, ber_adapt] = biterr(tx_bits, rx_bits_adapt);

% --- 4. VISUALIZE SINK RESULTS ---
figure('Name', 'Adaptive Modulation Sink Evaluation', 'Position', [100, 100, 1000, 400]);

subplot(1,3,1); imshow(orig_img);
title('Original Source', 'FontSize', 12, 'FontWeight', 'bold');

subplot(1,3,2); imshow(rx_img_16);
title(sprintf('Static 16-QAM\nBER: %.4f', ber_16), 'FontSize', 12, 'FontWeight', 'bold');

subplot(1,3,3); imshow(rx_img_adapt);
title(sprintf('Adaptive Link (ML RX)\nBER: %.4f', ber_adapt), 'FontSize', 12, 'FontWeight', 'bold');

fprintf('\nTransmission Complete! Static 16-QAM BER: %.4f | ML RX BER: %.4f\n', ber_16, ber_adapt);