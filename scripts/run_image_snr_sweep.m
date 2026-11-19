% run_image_snr_sweep.m
% Automates an image transmission sweep across multiple SNR points 
% to inspect noise artifacts and adaptive link performance.

clear; clc; close all;

rng(42, 'twister'); % Fixed random seed for reproducibility

project_root = fileparts(fileparts(mfilename('fullpath')));
out_dir      = fullfile(project_root, 'results', 'sweeps');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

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

% Define the SNR sweep points you want to test and inspect
snr_sweep = [-10, -5, 0, 5, 15, 25, 35]; 

fprintf('\nStarting Image SNR Sweep across %d test points...\n\n', length(snr_sweep));

for s = 1:length(snr_sweep)
    test_snr = snr_sweep(s);
    fprintf('--------------------------------------------------\n');
    fprintf('Testing SNR = %d dB...\n', test_snr);

    % --- 2. BASELINE: Static 16-QAM ---
    pad_len_16 = mod(4 - mod(num_bits, 4), 4);
    tx_bits_16 = [tx_bits; zeros(pad_len_16, 1)];
    tx_sig_16 = qammod(tx_bits_16, 16, InputType='bit', UnitAveragePower=true);
    rx_sig_16 = awgn(tx_sig_16, test_snr, 'measured');
    rx_bits_16 = qamdemod(rx_sig_16, 16, OutputType='bit', UnitAveragePower=true);
    
    if length(rx_bits_16) > num_bits
        rx_bits_16 = rx_bits_16(1:num_bits);
    end
    rx_bin_16 = char(reshape(rx_bits_16, 8, []).' + '0');
    rx_img_16 = reshape(uint8(bin2dec(rx_bin_16)), 128, 128);
    [~, ber_16] = biterr(tx_bits, rx_bits_16);

    % --- 3. ADAPTIVE: Cognitive Radio Link ---
    % A. TX Adaptation Rules (Mapping to clean human-readable names)
    if test_snr < 5
        tx_mod_str = 'BPSK';
        folder_str = 'psk_2';
        tx_bits_padded = tx_bits;
        tx_sig_adapt = pskmod(tx_bits_padded, 2, InputType='bit'); 
    elseif test_snr < 10
        tx_mod_str = 'QPSK';
        folder_str = 'psk_4';
        pad_len = mod(2 - mod(num_bits, 2), 2);
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = pskmod(tx_bits_padded, 4, InputType='bit');
    elseif test_snr < 15
        tx_mod_str = '8PSK';
        folder_str = 'psk_8';
        pad_len = mod(3 - mod(num_bits, 3), 3);
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = pskmod(tx_bits_padded, 8, InputType='bit');
    elseif test_snr < 20
        tx_mod_str = '16-QAM';
        folder_str = 'qam_16';
        pad_len = mod(4 - mod(num_bits, 4), 4);
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = qammod(tx_bits_padded, 16, InputType='bit', UnitAveragePower=true); 
    elseif test_snr < 25
        tx_mod_str = '32-QAM';
        folder_str = 'qam_32';
        pad_len = mod(5 - mod(num_bits, 5), 5);
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = qammod(tx_bits_padded, 32, InputType='bit', UnitAveragePower=true);
    elseif test_snr < 30
        tx_mod_str = '64-QAM';
        folder_str = 'qam_64';
        pad_len = mod(6 - mod(num_bits, 6), 6);
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = qammod(tx_bits_padded, 64, InputType='bit', UnitAveragePower=true); 
    elseif test_snr < 35
        tx_mod_str = '128-QAM';
        folder_str = 'qam_128';
        pad_len = mod(7 - mod(num_bits, 7), 7); 
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = qammod(tx_bits_padded, 128, InputType='bit', UnitAveragePower=true); 
    else
        tx_mod_str = '256-QAM';
        folder_str = 'qam_256';
        pad_len = mod(8 - mod(num_bits, 8), 8); 
        tx_bits_padded = [tx_bits; zeros(pad_len, 1)];
        tx_sig_adapt = qammod(tx_bits_padded, 256, InputType='bit', UnitAveragePower=true); 
    end

    rx_sig_adapt = awgn(tx_sig_adapt, test_snr, 'measured');

    % B. Dynamic Pilot Retrieval & Classification
    available_snrs = -10:5:35;
    [~, snr_idx] = min(abs(available_snrs - test_snr));
    closest_snr = available_snrs(snr_idx);

    pilot_search = fullfile(project_root, 'dataset', 'test', folder_str, sprintf('snr_%d', closest_snr), '*.csv');
    pilot_file = dir(pilot_search);
    if isempty(pilot_file)
        pilot_file = dir(fullfile(project_root, 'dataset', 'test', folder_str, 'snr_5', '*.csv'));
    end
    
    pilot_data = readmatrix(fullfile(pilot_file(1).folder, pilot_file(1).name));
    if size(pilot_data, 2) ~= 3 && size(pilot_data, 1) == 3
        pilot_data = pilot_data';
    end

    N = 1050; 
    raw_tensor = zeros(3, 1, N);
    raw_tensor(1, 1, :) = test_snr; 
    raw_tensor(2, 1, :) = pilot_data(1:N, 2)'; 
    raw_tensor(3, 1, :) = pilot_data(1:N, 3)'; 
    tensor_input = dlarray(raw_tensor, 'CBT');

    pred = predict(net, tensor_input, 'Acceleration', 'none');
    [~, class_idx] = max(extractdata(pred));

    folder_names = {'psk_2', 'psk_4', 'psk_8', 'qam_128', 'qam_16', 'qam_256', 'qam_32', 'qam_64'};
    human_labels = {'BPSK', 'QPSK', '8PSK', '128-QAM', '16-QAM', '256-QAM', '32-QAM', '64-QAM'};
    
    detected_folder = folder_names{class_idx};
    detected_mod = human_labels{class_idx};
    fprintf('  -> TX Mod: %-8s | RX Detected: %-8s\n', tx_mod_str, detected_mod);

    % C. Dynamic Demodulator
    switch detected_folder
        case 'psk_2'
            rx_bits_adapt = pskdemod(rx_sig_adapt, 2, OutputType='bit');
        case 'psk_4'
            rx_bits_adapt = pskdemod(rx_sig_adapt, 4, OutputType='bit');
        case 'psk_8'
            rx_bits_adapt = pskdemod(rx_sig_adapt, 8, OutputType='bit');
        case 'qam_16'
            rx_bits_adapt = qamdemod(rx_sig_adapt, 16, OutputType='bit', UnitAveragePower=true);
        case 'qam_32'
            rx_bits_adapt = qamdemod(rx_sig_adapt, 32, OutputType='bit', UnitAveragePower=true);
        case 'qam_64'
            rx_bits_adapt = qamdemod(rx_sig_adapt, 64, OutputType='bit', UnitAveragePower=true);
        case 'qam_128'
            rx_bits_adapt = qamdemod(rx_sig_adapt, 128, OutputType='bit', UnitAveragePower=true);
        case 'qam_256'
            rx_bits_adapt = qamdemod(rx_sig_adapt, 256, OutputType='bit', UnitAveragePower=true);
        otherwise
            rx_bits_adapt = qamdemod(rx_sig_adapt, 16, OutputType='bit', UnitAveragePower=true); 
    end

    % D. Frame Synchronization
    if length(rx_bits_adapt) > num_bits
        rx_bits_adapt = rx_bits_adapt(1:num_bits);
    elseif length(rx_bits_adapt) < num_bits
        rx_bits_adapt = [rx_bits_adapt; zeros(num_bits - length(rx_bits_adapt), 1)];
    end

    rx_bin_adapt = char(reshape(rx_bits_adapt, 8, []).' + '0');
    rx_img_adapt = reshape(uint8(bin2dec(rx_bin_adapt)), 128, 128);
    [~, ber_adapt] = biterr(tx_bits, rx_bits_adapt);

    % --- 4. SAVE PLOT TO DISK FOR INSPECTION ---
    fig = figure('Name', sprintf('SNR Sweep %d dB', test_snr), 'Position', [100, 100, 1000, 400], 'Visible', 'off');

    subplot(1,3,1); imshow(orig_img);
    title('Original Source', 'FontSize', 12, 'FontWeight', 'bold');

    subplot(1,3,2); imshow(rx_img_16);
    title(sprintf('Static 16-QAM (%d dB)\nBER: %.4f', test_snr, ber_16), 'FontSize', 11, 'FontWeight', 'bold');

    subplot(1,3,3); imshow(rx_img_adapt);
    title(sprintf('Adaptive Link (%s)\nBER: %.4f', tx_mod_str, ber_adapt), 'FontSize', 11, 'FontWeight', 'bold');

    filename = fullfile(out_dir, sprintf('sweep_snr_%d_dB.png', test_snr));
    exportgraphics(fig, filename, 'Resolution', 200);
    close(fig);
    fprintf('  -> Saved comparison plot as "%s"\n', filename);
end

fprintf('\n==================================================\n');
fprintf('SNR Sweep Complete! Check your folder for all saved comparison images.\n');