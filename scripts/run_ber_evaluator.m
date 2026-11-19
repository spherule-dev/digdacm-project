% run_ber_evaluator.m
% Evaluates Experimental BER vs Theoretical Bounds for the Paper

clear; clc; close all;

% Sweep parameters
snr_db = -10:2:20; 
snr_lin = 10.^(snr_db/10);
num_bits = 100000; % High bit count for smooth BER curves

% --- 1. THEORETICAL BOUNDS (The Math) ---
% BPSK Theoretical BER = Q(sqrt(2*Eb/No)). For BPSK, Eb/No = SNR.
ber_bpsk_theory = qfunc(sqrt(2*snr_lin));

% 16-QAM Theoretical BER. For 16-QAM, Eb/No = SNR / 4.
% Using the exact adjustment: (3/8)*erfc(sqrt( 0.4 * (snr_lin / 4) ))
ber_16qam_theory = (3/8)*erfc(sqrt(0.1*snr_lin));

% --- 2. EXPERIMENTAL MEASUREMENTS (The Simulation) ---
ber_bpsk_meas = zeros(size(snr_db));
ber_16qam_meas = zeros(size(snr_db));

fprintf('Running Data Integrity Evaluator...\n');

for i = 1:length(snr_db)
    current_snr = snr_db(i);

    % Fixed BPSK Link
    tx_bits_bpsk = randi([0 1], num_bits, 1);
    tx_sig_bpsk = pskmod(tx_bits_bpsk, 2, InputType='bit');
    rx_sig_bpsk = awgn(tx_sig_bpsk, current_snr, 'measured');
    rx_bits_bpsk = pskdemod(rx_sig_bpsk, 2, OutputType='bit');
    [~, ber_bpsk_meas(i)] = biterr(tx_bits_bpsk, rx_bits_bpsk);

    % Fixed 16-QAM Link
    tx_bits_16 = randi([0 1], num_bits, 1);
    tx_sig_16 = qammod(tx_bits_16, 16, InputType='bit', UnitAveragePower=true);
    rx_sig_16 = awgn(tx_sig_16, current_snr, 'measured');
    rx_bits_16 = qamdemod(rx_sig_16, 16, OutputType='bit', UnitAveragePower=true);
    [~, ber_16qam_meas(i)] = biterr(tx_bits_16, rx_bits_16);
end

% --- 3. PLOTTING THE RESULTS ---
figure('Name', 'BER Theory vs Measured', 'Position', [100, 100, 800, 600]);
semilogy(snr_db, ber_bpsk_theory, 'b-', 'LineWidth', 2); hold on;
semilogy(snr_db, ber_bpsk_meas, 'bo', 'MarkerSize', 8, 'LineWidth', 1.5);
semilogy(snr_db, ber_16qam_theory, 'r-', 'LineWidth', 2);
semilogy(snr_db, ber_16qam_meas, 'r^', 'MarkerSize', 8, 'LineWidth', 1.5);

grid on;
axis([-10 20 1e-5 1]);
xlabel('Signal-to-Noise Ratio (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Bit Error Rate (BER)', 'FontSize', 12, 'FontWeight', 'bold');
title('Theoretical vs. Measured BER over AWGN Channel', 'FontSize', 14, 'FontWeight', 'bold');
legend('BPSK (Theory)', 'BPSK (Measured)', '16-QAM (Theory)', '16-QAM (Measured)', 'Location', 'southwest');

fprintf('BER Evaluation Complete. Figure generated.\n');

project_root = fileparts(fileparts(mfilename('fullpath')));
out_dir = fullfile(project_root, 'results');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
exportgraphics(gcf, fullfile(out_dir, 'BER_Theory_vs_Measured.png'), 'Resolution', 300);