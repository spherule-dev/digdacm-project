classdef Unsqueeze_To_GemmLayer1001 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.

    %#ok<*PROPLC>
    %#ok<*NBRAK>
    %#ok<*INUSL>
    %#ok<*VARARG>
    properties (Learnable)
        classifier_0_weight
        classifier_0_bias
        classifier_4_weight
        classifier_4_bias
        classifier_6_weight
        classifier_6_bias
    end

    properties (State)
    end

    properties
        Vars
        NumDims
    end


    methods(Static, Hidden)
        % Specify the path to the class that will be used for codegen
        function name = matlabCodegenRedirect(~)
            name = 'rf_resnet_patched.coder.Unsqueeze_To_GemmLayer1001';
        end
    end


    methods
        function this = Unsqueeze_To_GemmLayer1001(name)
            this.Name = name;
            this.NumInputs = 2;
            this.OutputNames = {'predicted_modulation'};
        end

        function [predicted_modulation] = predict(this, rf_signal, relu_4)
            if isdlarray(rf_signal)
                rf_signal = stripdims(rf_signal);
            end
            if isdlarray(relu_4)
                relu_4 = stripdims(relu_4);
            end
            rf_signalNumDims = 3;
            relu_4NumDims = 3;
            rf_signal = rf_resnet_patched.ops.permuteInputVar(rf_signal, [2 1 3], 3);
            relu_4 = rf_resnet_patched.ops.permuteInputVar(relu_4, [2 1 3], 3);

            [predicted_modulation, predicted_modulationNumDims] = Unsqueeze_To_GemmGraph1002(this, rf_signal, relu_4, rf_signalNumDims, relu_4NumDims, false);
            predicted_modulation = rf_resnet_patched.ops.permuteOutputVar(predicted_modulation, ['as-is'], 2);

            predicted_modulation = dlarray(single(predicted_modulation), repmat('U', 1, max(2, predicted_modulationNumDims)));
        end

        function [predicted_modulation] = forward(this, rf_signal, relu_4)
            if isdlarray(rf_signal)
                rf_signal = stripdims(rf_signal);
            end
            if isdlarray(relu_4)
                relu_4 = stripdims(relu_4);
            end
            rf_signalNumDims = 3;
            relu_4NumDims = 3;
            rf_signal = rf_resnet_patched.ops.permuteInputVar(rf_signal, [2 1 3], 3);
            relu_4 = rf_resnet_patched.ops.permuteInputVar(relu_4, [2 1 3], 3);

            [predicted_modulation, predicted_modulationNumDims] = Unsqueeze_To_GemmGraph1002(this, rf_signal, relu_4, rf_signalNumDims, relu_4NumDims, true);
            predicted_modulation = rf_resnet_patched.ops.permuteOutputVar(predicted_modulation, ['as-is'], 2);

            predicted_modulation = dlarray(single(predicted_modulation), repmat('U', 1, max(2, predicted_modulationNumDims)));
        end

        function [predicted_modulation, predicted_modulationNumDims1011] = Unsqueeze_To_GemmGraph1002(this, rf_signal, relu_4, rf_signalNumDims, relu_4NumDims, Training)

            % Execute the operators:
            % Unsqueeze:
            [shape, unsqueeze_1NumDims] = rf_resnet_patched.ops.prepareUnsqueezeArgs(relu_4, this.Vars.val_53, relu_4NumDims);
            unsqueeze_1 = reshape(relu_4, shape);

            % Transpose:
            [perm, val_92NumDims] = rf_resnet_patched.ops.prepareTransposeArgs(this.Vars.TransposePerm1003, unsqueeze_1NumDims);
            if isempty(perm)
                val_92 = unsqueeze_1;
            else
                val_92 = permute(unsqueeze_1, perm);
            end

            % GatherND:
            [val_100, val_100NumDims] = rf_resnet_patched.ops.onnxGatherND(val_92, this.Vars.val_99, 0, val_92NumDims, this.NumDims.val_99);

            % Transpose:
            [perm, indexNumDims] = rf_resnet_patched.ops.prepareTransposeArgs(this.Vars.TransposePerm1004, val_100NumDims);
            if isempty(perm)
                index = val_100;
            else
                index = permute(val_100, perm);
            end

            % Where:
            [masked_fill, masked_fillNumDims] = rf_resnet_patched.ops.onnxWhere(this.Vars.ge1001, this.Vars.val_102, index, this.NumDims.ge1001, this.NumDims.val_102, indexNumDims);

            % Gather:
            [select_2, select_2NumDims] = rf_resnet_patched.ops.onnxGather(masked_fill, this.Vars.val_0, 3, masked_fillNumDims, this.NumDims.val_0);

            % Gather:
            [select_47, select_47NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_123, 4, select_2NumDims, this.NumDims.val_123);

            % Gather:
            [select_45, select_45NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_122, 4, select_2NumDims, this.NumDims.val_122);

            % Gather:
            [select_43, select_43NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_121, 4, select_2NumDims, this.NumDims.val_121);

            % Gather:
            [select_41, select_41NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_120, 4, select_2NumDims, this.NumDims.val_120);

            % Gather:
            [select_39, select_39NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_119, 4, select_2NumDims, this.NumDims.val_119);

            % Gather:
            [select_37, select_37NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_118, 4, select_2NumDims, this.NumDims.val_118);

            % Gather:
            [select_35, select_35NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_117, 4, select_2NumDims, this.NumDims.val_117);

            % Gather:
            [select_33, select_33NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_116, 4, select_2NumDims, this.NumDims.val_116);

            % Gather:
            [select_31, select_31NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_115, 4, select_2NumDims, this.NumDims.val_115);

            % Gather:
            [select_29, select_29NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_114, 4, select_2NumDims, this.NumDims.val_114);

            % Gather:
            [select_27, select_27NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_113, 4, select_2NumDims, this.NumDims.val_113);

            % Gather:
            [select_25, select_25NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_112, 4, select_2NumDims, this.NumDims.val_112);

            % Gather:
            [select_23, select_23NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_111, 4, select_2NumDims, this.NumDims.val_111);

            % Gather:
            [select_21, select_21NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_110, 4, select_2NumDims, this.NumDims.val_110);

            % Gather:
            [select_19, select_19NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_109, 4, select_2NumDims, this.NumDims.val_109);

            % Gather:
            [select_17, select_17NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_108, 4, select_2NumDims, this.NumDims.val_108);

            % Gather:
            [select_15, select_15NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_107, 4, select_2NumDims, this.NumDims.val_107);

            % Gather:
            [select_13, select_13NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_106, 4, select_2NumDims, this.NumDims.val_106);

            % Gather:
            [select_11, select_11NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_105, 4, select_2NumDims, this.NumDims.val_105);

            % Gather:
            [select_9, select_9NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_104, 4, select_2NumDims, this.NumDims.val_104);

            % Gather:
            [select_7, select_7NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_103, 4, select_2NumDims, this.NumDims.val_103);

            % Gather:
            [select_5, select_5NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_3, 4, select_2NumDims, this.NumDims.val_3);

            % Gather:
            [select_3, select_3NumDims] = rf_resnet_patched.ops.onnxGather(select_2, this.Vars.val_0, 4, select_2NumDims, this.NumDims.val_0);

            % Add:
            add_6 = select_3 + select_5;
            add_6NumDims = max(select_3NumDims, select_5NumDims);

            % Add:
            add_7 = add_6 + select_7;
            add_7NumDims = max(add_6NumDims, select_7NumDims);

            % Add:
            add_8 = add_7 + select_9;
            add_8NumDims = max(add_7NumDims, select_9NumDims);

            % Add:
            add_9 = add_8 + select_11;
            add_9NumDims = max(add_8NumDims, select_11NumDims);

            % Add:
            add_10 = add_9 + select_13;
            add_10NumDims = max(add_9NumDims, select_13NumDims);

            % Add:
            add_11 = add_10 + select_15;
            add_11NumDims = max(add_10NumDims, select_15NumDims);

            % Add:
            add_12 = add_11 + select_17;
            add_12NumDims = max(add_11NumDims, select_17NumDims);

            % Add:
            add_13 = add_12 + select_19;
            add_13NumDims = max(add_12NumDims, select_19NumDims);

            % Add:
            add_14 = add_13 + select_21;
            add_14NumDims = max(add_13NumDims, select_21NumDims);

            % Add:
            add_15 = add_14 + select_23;
            add_15NumDims = max(add_14NumDims, select_23NumDims);

            % Add:
            add_16 = add_15 + select_25;
            add_16NumDims = max(add_15NumDims, select_25NumDims);

            % Add:
            add_17 = add_16 + select_27;
            add_17NumDims = max(add_16NumDims, select_27NumDims);

            % Add:
            add_18 = add_17 + select_29;
            add_18NumDims = max(add_17NumDims, select_29NumDims);

            % Add:
            add_19 = add_18 + select_31;
            add_19NumDims = max(add_18NumDims, select_31NumDims);

            % Add:
            add_20 = add_19 + select_33;
            add_20NumDims = max(add_19NumDims, select_33NumDims);

            % Add:
            add_21 = add_20 + select_35;
            add_21NumDims = max(add_20NumDims, select_35NumDims);

            % Add:
            add_22 = add_21 + select_37;
            add_22NumDims = max(add_21NumDims, select_37NumDims);

            % Add:
            add_23 = add_22 + select_39;
            add_23NumDims = max(add_22NumDims, select_39NumDims);

            % Add:
            add_24 = add_23 + select_41;
            add_24NumDims = max(add_23NumDims, select_41NumDims);

            % Add:
            add_25 = add_24 + select_43;
            add_25NumDims = max(add_24NumDims, select_43NumDims);

            % Add:
            add_26 = add_25 + select_45;
            add_26NumDims = max(add_25NumDims, select_45NumDims);

            % Add:
            add_27 = add_26 + select_47;
            add_27NumDims = max(add_26NumDims, select_47NumDims);

            % Div:
            div_4 = add_27 ./ this.Vars.convert_element_type;
            div_4NumDims = max(add_27NumDims, this.NumDims.convert_element_type);

            % Squeeze:
            [squeeze1003, squeeze1003NumDims] = rf_resnet_patched.ops.onnxSqueeze(div_4, this.Vars.val_53, div_4NumDims);

            % Reshape:
            [shape, viewNumDims] = rf_resnet_patched.ops.prepareReshapeArgs(squeeze1003, this.Vars.val_127, squeeze1003NumDims, 1);
            view = reshape(squeeze1003, shape{:});

            % Gather:
            [select, selectNumDims] = rf_resnet_patched.ops.onnxGather(rf_signal, this.Vars.val_0, 1, rf_signalNumDims, this.NumDims.val_0);

            % Gather:
            [select_1, select_1NumDims] = rf_resnet_patched.ops.onnxGather(select, this.Vars.val_0, 1, selectNumDims, this.NumDims.val_0);

            % Unsqueeze:
            [shape, unsqueezeNumDims] = rf_resnet_patched.ops.prepareUnsqueezeArgs(select_1, this.Vars.val_6, select_1NumDims);
            unsqueeze = reshape(select_1, shape);

            % Div:
            div = unsqueeze ./ this.Vars.val_2;
            divNumDims = max(unsqueezeNumDims, this.NumDims.val_2);

            % Concat:
            [cat1000, cat1000NumDims] = rf_resnet_patched.ops.onnxConcat(1, {view, div}, [viewNumDims, divNumDims]);

            % Gemm:
            [A, B, C, alpha, beta, getitem_18NumDims] = rf_resnet_patched.ops.prepareGemmArgs(cat1000, this.classifier_0_weight, this.classifier_0_bias, this.Vars.Gemmalpha1005, this.Vars.Gemmbeta1006, 0, 1, this.NumDims.classifier_0_bias);
            getitem_18 = alpha*B*A + beta*C;

            % Relu:
            relu_5 = relu(dlarray(getitem_18));
            relu_5NumDims = getitem_18NumDims;

            % Gemm:
            [A, B, C, alpha, beta, linear_1NumDims] = rf_resnet_patched.ops.prepareGemmArgs(relu_5, this.classifier_4_weight, this.classifier_4_bias, this.Vars.Gemmalpha1007, this.Vars.Gemmbeta1008, 0, 1, this.NumDims.classifier_4_bias);
            linear_1 = alpha*B*A + beta*C;

            % Relu:
            relu_6 = relu(dlarray(linear_1));
            relu_6NumDims = linear_1NumDims;

            % Gemm:
            [A, B, C, alpha, beta, predicted_modulationNumDims] = rf_resnet_patched.ops.prepareGemmArgs(relu_6, this.classifier_6_weight, this.classifier_6_bias, this.Vars.Gemmalpha1009, this.Vars.Gemmbeta1010, 0, 1, this.NumDims.classifier_6_bias);
            predicted_modulation = alpha*B*A + beta*C;

            % Set graph output arguments
            predicted_modulationNumDims1011 = predicted_modulationNumDims;

        end

    end

end