classdef Unsqueeze_To_GemmLayer1001 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.
    %#codegen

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
        % Specify the properties of the class that will not be modified
        % after the first assignment.
        function p = matlabCodegenNontunableProperties(~)
            p = {
                % Constants, i.e., Vars, NumDims and all learnables and states
                'Vars'
                'NumDims'
                };
        end
    end


    methods(Static, Hidden)
        % Instantiate a codegenable layer instance from a MATLAB layer instance
        function this_cg = matlabCodegenToRedirected(mlInstance)
            this_cg = rf_resnet_patched.coder.Unsqueeze_To_GemmLayer1001(mlInstance);
        end
        function this_ml = matlabCodegenFromRedirected(cgInstance)
            this_ml = rf_resnet_patched.Unsqueeze_To_GemmLayer1001(cgInstance.Name);
            if isstruct(cgInstance.Vars)
                names = fieldnames(cgInstance.Vars);
                for i=1:numel(names)
                    fieldname = names{i};
                    this_ml.Vars.(fieldname) = dlarray(cgInstance.Vars.(fieldname));
                end
            else
                this_ml.Vars = [];
            end
            this_ml.NumDims = cgInstance.NumDims;
            this_ml.classifier_0_weight = cgInstance.classifier_0_weight;
            this_ml.classifier_0_bias = cgInstance.classifier_0_bias;
            this_ml.classifier_4_weight = cgInstance.classifier_4_weight;
            this_ml.classifier_4_bias = cgInstance.classifier_4_bias;
            this_ml.classifier_6_weight = cgInstance.classifier_6_weight;
            this_ml.classifier_6_bias = cgInstance.classifier_6_bias;
        end
    end

    methods
        function this = Unsqueeze_To_GemmLayer1001(mlInstance)
            this.Name = mlInstance.Name;
            this.NumInputs = 2;
            this.OutputNames = {'predicted_modulation'};
            if isstruct(mlInstance.Vars)
                names = fieldnames(mlInstance.Vars);
                for i=1:numel(names)
                    fieldname = names{i};
                    this.Vars.(fieldname) = rf_resnet_patched.coder.ops.extractIfDlarray(mlInstance.Vars.(fieldname));
                end
            else
                this.Vars = [];
            end

            this.NumDims = mlInstance.NumDims;
            this.classifier_0_weight = mlInstance.classifier_0_weight;
            this.classifier_0_bias = mlInstance.classifier_0_bias;
            this.classifier_4_weight = mlInstance.classifier_4_weight;
            this.classifier_4_bias = mlInstance.classifier_4_bias;
            this.classifier_6_weight = mlInstance.classifier_6_weight;
            this.classifier_6_bias = mlInstance.classifier_6_bias;
        end

        function [predicted_modulation] = predict(this, rf_signal__, relu_4__)
            if isdlarray(rf_signal__)
                rf_signal_ = stripdims(rf_signal__);
            else
                rf_signal_ = rf_signal__;
            end
            if isdlarray(relu_4__)
                relu_4_ = stripdims(relu_4__);
            else
                relu_4_ = relu_4__;
            end
            rf_signalNumDims = 3;
            relu_4NumDims = 3;
            rf_signal = rf_resnet_patched.coder.ops.permuteInputVar(rf_signal_, [2 1 3], 3);
            relu_4 = rf_resnet_patched.coder.ops.permuteInputVar(relu_4_, [2 1 3], 3);

            [predicted_modulation__, predicted_modulationNumDims__] = Unsqueeze_To_GemmGraph1002(this, rf_signal, relu_4, rf_signalNumDims, relu_4NumDims, false);
            predicted_modulation_ = rf_resnet_patched.coder.ops.permuteOutputVar(predicted_modulation__, ['as-is'], 2);

            predicted_modulation = dlarray(single(predicted_modulation_), repmat('U', 1, max(2, coder.const(predicted_modulationNumDims__))));
        end

        function [predicted_modulation, predicted_modulationNumDims1011] = Unsqueeze_To_GemmGraph1002(this, rf_signal, relu_4, rf_signalNumDims, relu_4NumDims, Training)

            % Execute the operators:
            % Unsqueeze:
            [shape1001, unsqueeze_1NumDims] = rf_resnet_patched.coder.ops.prepareUnsqueezeArgs(relu_4, this.Vars.val_53, coder.const(relu_4NumDims));
            unsqueeze_1 = reshape(relu_4, shape1001);

            % Transpose:
            [perm1002, val_92NumDims] = rf_resnet_patched.coder.ops.prepareTransposeArgs(this.Vars.TransposePerm1003, coder.const(unsqueeze_1NumDims));
            if isempty(perm1002)
                val_92 = unsqueeze_1;
            else
                val_92 = permute(rf_resnet_patched.coder.ops.extractIfDlarray(unsqueeze_1), perm1002);
            end

            % GatherND:
            [val_100, val_100NumDims] = rf_resnet_patched.coder.ops.onnxGatherND(val_92, this.Vars.val_99, 0, coder.const(val_92NumDims), this.NumDims.val_99);

            % Transpose:
            [perm1003, indexNumDims] = rf_resnet_patched.coder.ops.prepareTransposeArgs(this.Vars.TransposePerm1004, coder.const(val_100NumDims));
            if isempty(perm1003)
                index = val_100;
            else
                index = permute(rf_resnet_patched.coder.ops.extractIfDlarray(val_100), perm1003);
            end

            % Where:
            [masked_fill, masked_fillNumDims] = rf_resnet_patched.coder.ops.onnxWhere(this.Vars.ge1001, this.Vars.val_102, index, this.NumDims.ge1001, this.NumDims.val_102, coder.const(indexNumDims));

            % Gather:
            [select_2, select_2NumDims] = rf_resnet_patched.coder.ops.onnxGather(masked_fill, this.Vars.val_0, 3, coder.const(masked_fillNumDims), this.NumDims.val_0);

            % Gather:
            [select_47, select_47NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_123, 4, coder.const(select_2NumDims), this.NumDims.val_123);

            % Gather:
            [select_45, select_45NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_122, 4, coder.const(select_2NumDims), this.NumDims.val_122);

            % Gather:
            [select_43, select_43NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_121, 4, coder.const(select_2NumDims), this.NumDims.val_121);

            % Gather:
            [select_41, select_41NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_120, 4, coder.const(select_2NumDims), this.NumDims.val_120);

            % Gather:
            [select_39, select_39NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_119, 4, coder.const(select_2NumDims), this.NumDims.val_119);

            % Gather:
            [select_37, select_37NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_118, 4, coder.const(select_2NumDims), this.NumDims.val_118);

            % Gather:
            [select_35, select_35NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_117, 4, coder.const(select_2NumDims), this.NumDims.val_117);

            % Gather:
            [select_33, select_33NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_116, 4, coder.const(select_2NumDims), this.NumDims.val_116);

            % Gather:
            [select_31, select_31NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_115, 4, coder.const(select_2NumDims), this.NumDims.val_115);

            % Gather:
            [select_29, select_29NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_114, 4, coder.const(select_2NumDims), this.NumDims.val_114);

            % Gather:
            [select_27, select_27NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_113, 4, coder.const(select_2NumDims), this.NumDims.val_113);

            % Gather:
            [select_25, select_25NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_112, 4, coder.const(select_2NumDims), this.NumDims.val_112);

            % Gather:
            [select_23, select_23NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_111, 4, coder.const(select_2NumDims), this.NumDims.val_111);

            % Gather:
            [select_21, select_21NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_110, 4, coder.const(select_2NumDims), this.NumDims.val_110);

            % Gather:
            [select_19, select_19NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_109, 4, coder.const(select_2NumDims), this.NumDims.val_109);

            % Gather:
            [select_17, select_17NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_108, 4, coder.const(select_2NumDims), this.NumDims.val_108);

            % Gather:
            [select_15, select_15NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_107, 4, coder.const(select_2NumDims), this.NumDims.val_107);

            % Gather:
            [select_13, select_13NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_106, 4, coder.const(select_2NumDims), this.NumDims.val_106);

            % Gather:
            [select_11, select_11NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_105, 4, coder.const(select_2NumDims), this.NumDims.val_105);

            % Gather:
            [select_9, select_9NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_104, 4, coder.const(select_2NumDims), this.NumDims.val_104);

            % Gather:
            [select_7, select_7NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_103, 4, coder.const(select_2NumDims), this.NumDims.val_103);

            % Gather:
            [select_5, select_5NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_3, 4, coder.const(select_2NumDims), this.NumDims.val_3);

            % Gather:
            [select_3, select_3NumDims] = rf_resnet_patched.coder.ops.onnxGather(select_2, this.Vars.val_0, 4, coder.const(select_2NumDims), this.NumDims.val_0);

            % Add:
            add_6 = select_3 + select_5;
            add_6NumDims = max(coder.const(select_3NumDims), coder.const(select_5NumDims));

            % Add:
            add_7 = add_6 + select_7;
            add_7NumDims = max(coder.const(add_6NumDims), coder.const(select_7NumDims));

            % Add:
            add_8 = add_7 + select_9;
            add_8NumDims = max(coder.const(add_7NumDims), coder.const(select_9NumDims));

            % Add:
            add_9 = add_8 + select_11;
            add_9NumDims = max(coder.const(add_8NumDims), coder.const(select_11NumDims));

            % Add:
            add_10 = add_9 + select_13;
            add_10NumDims = max(coder.const(add_9NumDims), coder.const(select_13NumDims));

            % Add:
            add_11 = add_10 + select_15;
            add_11NumDims = max(coder.const(add_10NumDims), coder.const(select_15NumDims));

            % Add:
            add_12 = add_11 + select_17;
            add_12NumDims = max(coder.const(add_11NumDims), coder.const(select_17NumDims));

            % Add:
            add_13 = add_12 + select_19;
            add_13NumDims = max(coder.const(add_12NumDims), coder.const(select_19NumDims));

            % Add:
            add_14 = add_13 + select_21;
            add_14NumDims = max(coder.const(add_13NumDims), coder.const(select_21NumDims));

            % Add:
            add_15 = add_14 + select_23;
            add_15NumDims = max(coder.const(add_14NumDims), coder.const(select_23NumDims));

            % Add:
            add_16 = add_15 + select_25;
            add_16NumDims = max(coder.const(add_15NumDims), coder.const(select_25NumDims));

            % Add:
            add_17 = add_16 + select_27;
            add_17NumDims = max(coder.const(add_16NumDims), coder.const(select_27NumDims));

            % Add:
            add_18 = add_17 + select_29;
            add_18NumDims = max(coder.const(add_17NumDims), coder.const(select_29NumDims));

            % Add:
            add_19 = add_18 + select_31;
            add_19NumDims = max(coder.const(add_18NumDims), coder.const(select_31NumDims));

            % Add:
            add_20 = add_19 + select_33;
            add_20NumDims = max(coder.const(add_19NumDims), coder.const(select_33NumDims));

            % Add:
            add_21 = add_20 + select_35;
            add_21NumDims = max(coder.const(add_20NumDims), coder.const(select_35NumDims));

            % Add:
            add_22 = add_21 + select_37;
            add_22NumDims = max(coder.const(add_21NumDims), coder.const(select_37NumDims));

            % Add:
            add_23 = add_22 + select_39;
            add_23NumDims = max(coder.const(add_22NumDims), coder.const(select_39NumDims));

            % Add:
            add_24 = add_23 + select_41;
            add_24NumDims = max(coder.const(add_23NumDims), coder.const(select_41NumDims));

            % Add:
            add_25 = add_24 + select_43;
            add_25NumDims = max(coder.const(add_24NumDims), coder.const(select_43NumDims));

            % Add:
            add_26 = add_25 + select_45;
            add_26NumDims = max(coder.const(add_25NumDims), coder.const(select_45NumDims));

            % Add:
            add_27 = add_26 + select_47;
            add_27NumDims = max(coder.const(add_26NumDims), coder.const(select_47NumDims));

            % Div:
            div_4 = add_27 ./ this.Vars.convert_element_type;
            div_4NumDims = max(coder.const(add_27NumDims), this.NumDims.convert_element_type);

            % Squeeze:
            [squeeze1003, squeeze1003NumDims] = rf_resnet_patched.coder.ops.onnxSqueeze(div_4, this.Vars.val_53, coder.const(div_4NumDims));

            % Reshape:
            [shape1004, viewNumDims] = rf_resnet_patched.coder.ops.prepareReshapeArgs(squeeze1003, this.Vars.val_127, coder.const(squeeze1003NumDims), 1);
            view = reshape(squeeze1003, shape1004{:});

            % Gather:
            [select, selectNumDims] = rf_resnet_patched.coder.ops.onnxGather(rf_signal, this.Vars.val_0, 1, coder.const(rf_signalNumDims), this.NumDims.val_0);

            % Gather:
            [select_1, select_1NumDims] = rf_resnet_patched.coder.ops.onnxGather(select, this.Vars.val_0, 1, coder.const(selectNumDims), this.NumDims.val_0);

            % Unsqueeze:
            [shape1005, unsqueezeNumDims] = rf_resnet_patched.coder.ops.prepareUnsqueezeArgs(select_1, this.Vars.val_6, coder.const(select_1NumDims));
            unsqueeze = reshape(select_1, shape1005);

            % Div:
            div = unsqueeze ./ this.Vars.val_2;
            divNumDims = max(coder.const(unsqueezeNumDims), this.NumDims.val_2);

            % Concat:
            [cat1000, cat1000NumDims] = rf_resnet_patched.coder.ops.onnxConcat(1, {view, div}, [coder.const(viewNumDims), coder.const(divNumDims)]);

            % Gemm:
            [A1006, B1007, C1008, alpha1009, beta1010, getitem_18NumDims] = rf_resnet_patched.coder.ops.prepareGemmArgs(cat1000, this.classifier_0_weight, this.classifier_0_bias, this.Vars.Gemmalpha1005, this.Vars.Gemmbeta1006, 0, 1, this.NumDims.classifier_0_bias);
            getitem_18 = alpha1009*B1007*A1006 + beta1010*C1008;

            % Relu:
            X1011 = dlarray(rf_resnet_patched.coder.ops.extractIfDlarray(getitem_18));
            Y1012 = relu(X1011);
            relu_5 = rf_resnet_patched.coder.ops.extractIfDlarray(Y1012);
            relu_5NumDims = coder.const(getitem_18NumDims);

            % Gemm:
            [A1013, B1014, C1015, alpha1016, beta1017, linear_1NumDims] = rf_resnet_patched.coder.ops.prepareGemmArgs(relu_5, this.classifier_4_weight, this.classifier_4_bias, this.Vars.Gemmalpha1007, this.Vars.Gemmbeta1008, 0, 1, this.NumDims.classifier_4_bias);
            linear_1 = alpha1016*B1014*A1013 + beta1017*C1015;

            % Relu:
            X1018 = dlarray(rf_resnet_patched.coder.ops.extractIfDlarray(linear_1));
            Y1019 = relu(X1018);
            relu_6 = rf_resnet_patched.coder.ops.extractIfDlarray(Y1019);
            relu_6NumDims = coder.const(linear_1NumDims);

            % Gemm:
            [A1020, B1021, C1022, alpha1023, beta1024, predicted_modulationNumDims] = rf_resnet_patched.coder.ops.prepareGemmArgs(relu_6, this.classifier_6_weight, this.classifier_6_bias, this.Vars.Gemmalpha1009, this.Vars.Gemmbeta1010, 0, 1, this.NumDims.classifier_6_bias);
            predicted_modulation = alpha1023*B1021*A1020 + beta1024*C1022;

            % Set graph output arguments
            predicted_modulationNumDims1011 = coder.const(predicted_modulationNumDims);

        end

    end

end