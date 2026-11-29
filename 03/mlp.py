import numpy as np
import edf


# MLP with nLayers hidden layers of nHiddens neurons. If NormClass is given, a normalization
# node is inserted between the affine node and the activation function of every hidden layer.
class MLP:
    def __init__(self, nInputs, nHiddens, nOutputs, nLayers, ActivationClass, NormClass=None):
        self.nInputs = nInputs
        self.nHiddens = nHiddens
        self.nOutputs = nOutputs
        self.nLayers = nLayers
        self.ActivationClass = ActivationClass
        self.NormClass = NormClass

        edf.clear_compgraph()
        weight_params = []
        hidden_nodes = []
        layer_shapes = [nInputs,] + [nHiddens,]*nLayers + [nOutputs,]

        x_node = edf.Input()
        y_node = edf.Input()

        h = x_node
        for i in range(1, len(layer_shapes)):
            param = edf.AffineParams(layer_shapes[i - 1], layer_shapes[i])
            weight_params.append(param)
            if i < len(layer_shapes) - 1: # if not last layer
                a = edf.Affine(param, h)
                if NormClass is not None:
                    a = NormClass(a, layer_shapes[i])
                h = ActivationClass(a)
                hidden_nodes.append(h)
            else:
                h = edf.Softmax(edf.Affine(param, h))

        self.prob_node = h
        self.loss_node = edf.CrossEntropyLoss(h, y_node)
        self.x_node = x_node
        self.y_node = y_node
        self.weight_params = weight_params
        self.hidden_nodes = hidden_nodes   # the outputs of the activation functions of the hidden layers

        # the computational graph of this network (EDF works on one graph at a time, see forward())
        self.CompNodes = edf.CompNodes
        self.Parameters = edf.Parameters

    def forward(self, X, y=None):
        if y is None:
            y = np.ones_like(X[:,0], dtype=np.int32)

        # make this network the current graph of EDF, in case another network was created in the meantime
        edf.CompNodes = self.CompNodes
        edf.Parameters = self.Parameters

        self.x_node.value = X
        self.y_node.value = y

        edf.Forward()
        output = self.prob_node.value

        return output
