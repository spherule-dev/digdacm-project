%% 1. Initialize Workspace & Set SNR
project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(project_root));
clear functions;            % Flush cached Simulink MATLAB functions
init_simulink;              % Loads orig_img, tx_bits, and scrambler_seq
test_snr = 30;              % <-- Change SNR here to test different modulations

%% 2. Run Simulink Simulation
model_name = 'file_transmission_model';
fprintf('Running %s at SNR = %d dB...\n', model_name, test_snr);
out = sim(model_name);

%% 3. Extract Bits & Compute BER
% Grab the last full 131,072-bit frame (works for Stop Time = 0 or 1)
if isa(out.rx_bits_out, 'timeseries')
    raw_data = out.rx_bits_out.Data(:);
else
    raw_data = out.rx_bits_out(:);
end
rx_bits  = raw_data(end - 131071 : end);

[num_err, ber] = biterr(tx_bits, rx_bits);
fprintf('Results @ %d dB -> Bit Errors: %d | BER: %.5f\n', test_snr, num_err, ber);

%% 4. Reconstruct & Plot Images
rx_bin = char(reshape(rx_bits, 8, []).' + '0');
rx_img = reshape(uint8(bin2dec(rx_bin)), 128, 128);

figure('Name', sprintf('AMC Simulation (%d dB)', test_snr), 'Color', 'w');
subplot(1, 2, 1);
imshow(orig_img);
title('Original Image');

subplot(1, 2, 2);
imshow(rx_img);
title(sprintf('Simulink RX @ %d dB\n(BER: %.5f)', test_snr, ber));