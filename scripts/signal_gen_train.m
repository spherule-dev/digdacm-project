clear;
rng(99); 

project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(project_root)); % Ensures Simulink finds signal_generation.slx
root_dir = fullfile(project_root, 'dataset', 'train');
mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_16', 'qam_32', 'qam_64', 'qam_128', 'qam_256'};

if exist(root_dir, 'dir'), rmdir(root_dir, 's'); end

model = 'signal_generation';

% 5 dB steps and 2000 trials for fast, robust training
snr_range = -10:5:35; 
num_trials = 2000;    

load_system(model);
true_dir = fullfile(root_dir, 'true_value');
if ~exist(true_dir, 'dir'), mkdir(true_dir); end

for trial = 1:num_trials
    fprintf('Processing Train Trial %d of %d...\n', trial, num_trials);

    tx_bits = randi([0 1], 8400, 1);

    fid_bits = fopen(fullfile(true_dir, sprintf('trial_%d.csv', trial)), 'w');
    fprintf(fid_bits, '%d\n', tx_bits);
    fclose(fid_bits);

    in = Simulink.SimulationInput(model);
    in = in.setVariable('tx_bits', tx_bits);
    in = in.setModelParameter('SimulationMode', 'normal');
    in = in.setModelParameter('ReturnWorkspaceOutputs', 'on');

    out = sim(in);

    if ~isempty(out.ErrorMessage)
        warning('Trial %d failed: %s', trial, out.ErrorMessage);
        continue;
    end

    for m = 1:length(mod_names)
        mod_name = mod_names{m};

        iq_clean = reshape(out.(mod_name), [], 2);

        avg_power = mean(iq_clean(:, 1).^2 + iq_clean(:, 2).^2);
        iq_norm = iq_clean / sqrt(avg_power);
        complex_sig = complex(iq_norm(:,1), iq_norm(:,2));

        for current_snr = snr_range
            noisy_complex = awgn(complex_sig, current_snr, 'measured');
            iq_noisy = [real(noisy_complex), imag(noisy_complex)];

            snr_col = current_snr * ones(size(iq_noisy, 1), 1);
            final_matrix = [snr_col, iq_noisy];

            % --- TRUNCATE TO MATCH PYTORCH ---
            % Saves 97% of disk space and I/O time
            final_matrix = final_matrix(1:min(1050, end), :);

            save_dir = fullfile(root_dir, mod_name, sprintf('snr_%d', current_snr));
            if ~exist(save_dir, 'dir'), mkdir(save_dir); end

            file_path = fullfile(save_dir, sprintf('trial_%d.csv', trial));
            fid = fopen(file_path, 'w');
            fprintf(fid, '%.6f,%.6f,%.6f\n', final_matrix'); 
            fclose(fid);
        end
    end
end
fprintf('\n=== TRAIN DATASET COMPLETE ===\n');