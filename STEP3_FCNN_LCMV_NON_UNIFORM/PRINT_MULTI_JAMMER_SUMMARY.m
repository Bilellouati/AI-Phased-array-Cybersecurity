function PRINT_MULTI_JAMMER_SUMMARY(FILE_ID, PARAMETERS, DATASET, ...
    TRAIN_SET, VALID_SET, TEST_SET, MODELS, MODEL_TAGS, MODEL_NAMES, ...
    SUMMARY, TIMING, TIMED_MODEL_INDEX)
% Print the experiment summary to FILE_ID (1 = command window, or a file).
% Contents: fixed scenario, dataset, networks, test results per number of
% jammers for every network, and computation times.

P = PARAMETERS;
MAX_K = DATASET.MAX_NUM_JAMMERS;
fprintf(FILE_ID, '\n====== FCNN vs LCMV : STEP 3 (non-uniform array, 1 to %d jammers) ======\n', MAX_K);

%% .. Fixed scenario ..
fprintf(FILE_ID, '\n-- Fixed scenario --\n');
fprintf(FILE_ID, 'Array                 : linear, %d elements, non-uniform, length %.2f lambda\n', ...
    numel(P.ELEMENT_POSITIONS_WL), range(P.ELEMENT_POSITIONS_WL));
fprintf(FILE_ID, 'Element positions     : %s lambda\n', mat2str(P.ELEMENT_POSITIONS_WL));
fprintf(FILE_ID, 'Frequency             : %.3f GHz\n', P.FREQUENCY_HZ/1e9);
fprintf(FILE_ID, 'Observation cut       : phi = %g deg\n', P.PHI_DEG);
fprintf(FILE_ID, 'Noise power           : %g\n', P.NOISE_POWER);
fprintf(FILE_ID, 'Power of each jammer  : %g (INR = %.1f dB)\n', P.INT_POWER, ...
    10*log10(P.INT_POWER/P.NOISE_POWER));
fprintf(FILE_ID, 'Signal power (SINR)   : %g\n', P.SIGNAL_POWER);
fprintf(FILE_ID, 'Diagonal loading      : %g\n', P.DIAGONAL_LOADING);

%% .. Dataset ..
fprintf(FILE_ID, '\n-- Dataset (labels from the reference LCMV beamformer) --\n');
fprintf(FILE_ID, 'Number of jammers K   : 1 to %d, %d random scenarios per K\n', ...
    MAX_K, P.NUM_SCENARIOS_PER_K);
fprintf(FILE_ID, 'Directions            : continuous, uniform in [%g, %g] deg\n', ...
    P.THETA_MIN_DEG, P.THETA_MAX_DEG);
fprintf(FILE_ID, 'Minimum separation    : any two directions >= %g deg (user included)\n', ...
    P.MIN_SEPARATION_DEG);
fprintf(FILE_ID, 'Number of scenarios   : %d\n', DATASET.NUM_EXAMPLES);
fprintf(FILE_ID, 'Train / valid / test  : %d / %d / %d (split per K, seed %d)\n', ...
    TRAIN_SET.NUM_EXAMPLES, VALID_SET.NUM_EXAMPLES, TEST_SET.NUM_EXAMPLES, P.RANDOM_SEED);
fprintf(FILE_ID, 'Test scenarios        : none of them used in training (checked)\n');

%% .. Networks ..
fprintf(FILE_ID, '\n-- Networks --\n');
if isfield(PARAMETERS, 'INPUT_ENCODING') && strcmp(PARAMETERS.INPUT_ENCODING, 'steering_slots')
    fprintf(FILE_ID, 'Inputs  (%d)          : [sin, cos, cos(phase_n), sin(phase_n)](THETA_DES)\n', ...
        MODELS{1}.LAYER_SIZES(1));
    fprintf(FILE_ID, '                        + %d slots x [same, present](THETA_J), phase_n = 2 pi x_n sin(theta)\n', ...
        MAX_K);
else
    fprintf(FILE_ID, 'Inputs  (%d)          : [sin, cos](THETA_DES) + %d slots x [sin, cos, present](THETA_J)\n', ...
        MODELS{1}.LAYER_SIZES(1), MAX_K);
end
fprintf(FILE_ID, 'Outputs (%d)          : [real, imag](W/||W||), rescaled after prediction\n', ...
    MODELS{1}.LAYER_SIZES(end));
fprintf(FILE_ID, '                        so that W'' a(THETA_DES) = 1 exactly\n');
fprintf(FILE_ID, 'Layer sizes           : %s, hidden activation %s, linear output\n', ...
    mat2str(MODELS{1}.LAYER_SIZES), MODELS{1}.ACTIVATION);
fprintf(FILE_ID, 'Trainable parameters  : %d\n', MODELS{1}.NUM_PARAMETERS);
fprintf(FILE_ID, 'Training              : AdamW, batch %d, lr %.1e -> %.1e (cosine), weight decay %.0e\n', ...
    P.BATCH_SIZE, P.LEARNING_RATE, P.FINAL_LEARNING_RATE, P.WEIGHT_DECAY);
fprintf(FILE_ID, 'Early stopping        : patience %d epochs (validation loss)\n', P.VALIDATION_PATIENCE);
for MODEL_INDEX = 1:numel(MODELS)
    M = MODELS{MODEL_INDEX};
    fprintf(FILE_ID, '%-22s: loss = MSE + %g x physics | best epoch %d of %d | valid loss %.3e | %.0f s\n', ...
        MODEL_NAMES{MODEL_INDEX}, M.PHYSICS_WEIGHT, M.BEST_EPOCH, M.NUM_EPOCHS_RUN, ...
        M.BEST_VALID_LOSS, M.TRAINING_TIME_S);
end

%% .. Results per number of jammers ..
fprintf(FILE_ID, '\n-- Performance on the test set (%d unseen scenarios) --\n', TEST_SET.NUM_EXAMPLES);
fprintf(FILE_ID, 'Worst null = shallowest null of the scenario (max over its jammers).\n');
for MODEL_INDEX = 1:numel(MODEL_TAGS)
    S = SUMMARY.(MODEL_TAGS{MODEL_INDEX});
    fprintf(FILE_ID, '\n%s\n', MODEL_NAMES{MODEL_INDEX});
    fprintf(FILE_ID, '%-5s %6s | %12s %12s %10s | %12s %12s | %11s %11s\n', 'K', 'tests', ...
        'worst null', 'worst null', 'null<=', 'SINR loss', 'SINR loss', 'NMSE', 'NMSE');
    fprintf(FILE_ID, '%-5s %6s | %12s %12s %10s | %12s %12s | %11s %11s\n', '', '', ...
        'median[dB]', '95th pct[dB]', sprintf('%g dB', SUMMARY.NULL_DEPTH_TARGET_DB), ...
        'median[dB]', '95th pct[dB]', 'median[dB]', 'mean[dB]');
    for K_INDEX = 1:MAX_K + 1
        if K_INDEX <= MAX_K
            LABEL = sprintf('%d', K_INDEX);
        else
            LABEL = 'all';
        end
        fprintf(FILE_ID, '%-5s %6d | %12.1f %12.1f %9.1f%% | %12.3f %12.3f | %11.1f %11.1f\n', ...
            LABEL, S(K_INDEX).NUM_EXAMPLES, S(K_INDEX).WORST_NULL_DB.MEDIAN, ...
            S(K_INDEX).WORST_NULL_DB.P95, S(K_INDEX).NULL_BELOW_TARGET_PCT, ...
            S(K_INDEX).SINR_LOSS_DB.MEDIAN, S(K_INDEX).SINR_LOSS_DB.P95, ...
            S(K_INDEX).WEIGHT_NMSE_DB.MEDIAN, S(K_INDEX).MEAN_NMSE_DB);
    end
    fprintf(FILE_ID, 'Desired gain: max |error| %.2e dB (exact by rescaling)\n', ...
        S(MAX_K + 1).ABS_DES_GAIN_DB.MAX);
end

fprintf(FILE_ID, '\nLCMV reference\n');
fprintf(FILE_ID, '%-5s | %16s %16s\n', 'K', 'median SINR [dB]', 'worst null [dB]');
for K_INDEX = 1:MAX_K
    fprintf(FILE_ID, '%-5d | %16.2f %16.1f\n', K_INDEX, ...
        SUMMARY.LCMV(K_INDEX).SINR_DB.MEDIAN, SUMMARY.LCMV(K_INDEX).WORST_NULL_DB.MAX);
end
fprintf(FILE_ID, '(95th pct: unfavourable side. -300 dB: numerical floor of an exact null.)\n');

%% .. Computation time ..
fprintf(FILE_ID, '\n-- Computation time per scenario (%s) --\n', MODEL_NAMES{TIMED_MODEL_INDEX});
fprintf(FILE_ID, '%-5s | %10s %18s %18s\n', 'K', 'LCMV [us]', 'FCNN single [us]', 'FCNN batch [us]');
for K_INDEX = 1:MAX_K
    fprintf(FILE_ID, '%-5d | %10.1f %18.1f %18.2f\n', K_INDEX, ...
        TIMING(K_INDEX).LCMV_PER_EXAMPLE_US, TIMING(K_INDEX).FCNN_PER_EXAMPLE_US, ...
        TIMING(K_INDEX).FCNN_BATCH_PER_EXAMPLE_US);
end
fprintf(FILE_ID, '================================================================\n');
end
