clear
% root_dir = 'dataset/train';
% mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_16', 'qam_32', 'qam_64', 'qam_128', 'qam_256'};
% % Dataset Train Generation
% if exist(root_dir, 'dir'), rmdir(root_dir); end
% for trial = 1:100
%     fprintf('Trial %d:\n', trial);
%     tx_bits = randi([0 1], 840, 1);
%     true_dir = fullfile(root_dir, 'true_value');
%     if ~exist(true_dir, 'dir'), mkdir(true_dir); end
%     writematrix(tx_bits, fullfile(true_dir, sprintf('trial_%d.csv', trial)));
%     for current_snr = -10:1:35
%         fprintf('T%d, SNR: %d\n', trial, current_snr);
%         sim_snr = current_snr;
%         out = sim('signal_generation.slx');
%         for m = 1:length(mod_names)
%             mod_name = mod_names{m};
%             iq_matrix = out.(mod_name);
%             snr_col = current_snr * ones(size(iq_matrix, 1), 1);
%             final_matrix = [snr_col, iq_matrix];
%             save_dir = fullfile(root_dir, mod_name, sprintf('snr_%d', current_snr));
%             if ~exist(save_dir, 'dir'), mkdir(save_dir); end
%             writematrix(final_matrix, fullfile(save_dir, sprintf('trial_%d.csv', trial)));
%         end
%     end
% end

root_dir = 'dataset/train';
mod_names = {'psk_2', 'psk_4', 'psk_8', 'qam_16', 'qam_32', 'qam_64', 'qam_128', 'qam_256'};
if exist(root_dir, 'dir'), rmdir(root_dir, Recursive=true); end
model = 'signal_generation';
snr_range = -10:1:35;
num_trials = 100;
total_sims = num_trials * length(snr_range);
simIn(total_sims) = Simulink.SimulationInput(model);
sim_tags = struct('trial', cell(1, total_sims), 'snr', cell(1, total_sims));

idx = 1;
for trial = 1:num_trials
    tx_bits = randi([0 1], 840, 1);
    true_dir = fullfile(root_dir, 'true_value');
    if ~exist(true_dir, 'dir'), mkdir(true_dir); end
    writematrix(tx_bits, fullfile(true_dir, sprintf('trial_%d.csv', trial)));
    for current_snr = snr_range
        in = Simulink.SimulationInput(model);
        in = in.setVariable('tx_bits', tx_bits);
        in = in.setVariable('sim_snr', current_snr);
        in = in.setModelParameter('SimulationMode', 'rapid-accelerator');

        sim_tags(idx).trial = trial;
        sim_tags(idx).snr = current_snr;

        simIn(idx) = in;
        idx = idx + 1;
    end
end

outArray = parsim(simIn, 'ShowProgress', 'on');

for i = 1:length(outArray)
    out = outArray(i);
    current_trial = sim_tags(i).trial;
    current_snr = sim_tags(i).snr;
    
    for m = 1:length(mod_names)
        mod_name = mod_names{m};
        iq_matrix = reshape(out.(mod_name), [], 2);
        snr_col = current_snr * ones(size(iq_matrix, 1), 1);
        final_matrix = [snr_col, iq_matrix];
        
        save_dir = fullfile('dataset/train', mod_name, sprintf('snr_%d', current_snr));
        if ~exist(save_dir, 'dir'), mkdir(save_dir); end
        writematrix(final_matrix, fullfile(save_dir, sprintf('trial_%d.csv', current_trial)));
    end
end