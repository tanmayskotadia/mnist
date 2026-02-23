import numpy as np
from cnn_layers import (
    ConvLayer, MaxPoolLayer, ReLULayer, FlattenLayer,
    FCLayer, BatchNormLayer, DropoutLayer, SoftmaxCrossEntropyLoss
)


class LeNetScratch:
    def __init__(self, num_classes=10, dropout_fc1=0.4, dropout_fc2=0.3):
        self.conv1 = ConvLayer(in_channels=1, out_channels=8, kernel_size=3, stride=1, pad=1)
        self.bn1 = BatchNormLayer(8)
        self.relu1 = ReLULayer()
        self.pool1 = MaxPoolLayer(pool_size=2)
        self.conv2 = ConvLayer(in_channels=8, out_channels=16, kernel_size=3, stride=1, pad=1)
        self.bn2 = BatchNormLayer(16)
        self.relu2 = ReLULayer()
        self.pool2 = MaxPoolLayer(pool_size=2)
        self.flatten = FlattenLayer()
        self.drop1 = DropoutLayer(rate=dropout_fc1)
        self.fc1 = FCLayer(16 * 7 * 7, 128)
        self.bn3 = BatchNormLayer(128)
        self.relu3 = ReLULayer()
        self.drop2 = DropoutLayer(rate=dropout_fc2)
        self.fc2 = FCLayer(128, num_classes)
        self.loss_fn = SoftmaxCrossEntropyLoss()
        self._param_layers = [self.conv1, self.bn1, self.conv2, self.bn2, self.fc1, self.bn3, self.fc2]

    def train_mode(self):
        for layer in [self.bn1, self.bn2, self.bn3, self.drop1, self.drop2]:
            layer.training = True

    def eval_mode(self):
        for layer in [self.bn1, self.bn2, self.bn3, self.drop1, self.drop2]:
            layer.training = False

    def forward(self, x, labels=None):
        h = self.conv1.forward(x)
        h = self._bn_conv_forward(self.bn1, h)
        h = self.relu1.forward(h)
        h = self.pool1.forward(h)
        h = self.conv2.forward(h)
        h = self._bn_conv_forward(self.bn2, h)
        h = self.relu2.forward(h)
        h = self.pool2.forward(h)
        h = self.flatten.forward(h)
        h = self.drop1.forward(h)
        h = self.fc1.forward(h)
        h = self.bn3.forward(h)
        h = self.relu3.forward(h)
        h = self.drop2.forward(h)
        logits = self.fc2.forward(h)
        if labels is not None:
            loss = self.loss_fn.forward(logits, labels)
            return logits, loss
        return logits

    def backward(self):
        d = self.loss_fn.backward()
        d = self.fc2.backward(d)
        d = self.drop2.backward(d)
        d = self.relu3.backward(d)
        d = self.bn3.backward(d)
        d = self.fc1.backward(d)
        d = self.drop1.backward(d)
        d = self.flatten.backward(d)
        d = self.pool2.backward(d)
        d = self.relu2.backward(d)
        d = self._bn_conv_backward(self.bn2, d)
        d = self.conv2.backward(d)
        d = self.pool1.backward(d)
        d = self.relu1.backward(d)
        d = self._bn_conv_backward(self.bn1, d)
        d = self.conv1.backward(d)
        return d

    def update(self, lr, momentum=0.9, weight_decay=1e-4):
        for layer in self._param_layers:
            layer.update(lr, momentum, weight_decay)

    def predict(self, x):
        logits = self.forward(x)
        return self.loss_fn.predict(logits)

    def save(self, path):
        np.savez(path,
                 conv1_W=self.conv1.W, conv1_b=self.conv1.b,
                 bn1_gamma=self.bn1.gamma, bn1_beta=self.bn1.beta,
                 bn1_rm=self.bn1.running_mean, bn1_rv=self.bn1.running_var,
                 conv2_W=self.conv2.W, conv2_b=self.conv2.b,
                 bn2_gamma=self.bn2.gamma, bn2_beta=self.bn2.beta,
                 bn2_rm=self.bn2.running_mean, bn2_rv=self.bn2.running_var,
                 fc1_W=self.fc1.W, fc1_b=self.fc1.b,
                 bn3_gamma=self.bn3.gamma, bn3_beta=self.bn3.beta,
                 bn3_rm=self.bn3.running_mean, bn3_rv=self.bn3.running_var,
                 fc2_W=self.fc2.W, fc2_b=self.fc2.b)

    def load(self, path):
        d = np.load(path)
        self.conv1.W, self.conv1.b = d['conv1_W'], d['conv1_b']
        self.bn1.gamma, self.bn1.beta = d['bn1_gamma'], d['bn1_beta']
        self.bn1.running_mean, self.bn1.running_var = d['bn1_rm'], d['bn1_rv']
        self.conv2.W, self.conv2.b = d['conv2_W'], d['conv2_b']
        self.bn2.gamma, self.bn2.beta = d['bn2_gamma'], d['bn2_beta']
        self.bn2.running_mean, self.bn2.running_var = d['bn2_rm'], d['bn2_rv']
        self.fc1.W, self.fc1.b = d['fc1_W'], d['fc1_b']
        self.bn3.gamma, self.bn3.beta = d['bn3_gamma'], d['bn3_beta']
        self.bn3.running_mean, self.bn3.running_var = d['bn3_rm'], d['bn3_rv']
        self.fc2.W, self.fc2.b = d['fc2_W'], d['fc2_b']

    @staticmethod
    def _bn_conv_forward(bn_layer, x):
        N, C, H, W = x.shape
        x_r = x.transpose(0, 2, 3, 1).reshape(-1, C)
        out = bn_layer.forward(x_r)
        return out.reshape(N, H, W, C).transpose(0, 3, 1, 2)

    @staticmethod
    def _bn_conv_backward(bn_layer, d_out):
        N, C, H, W = d_out.shape
        d_r = d_out.transpose(0, 2, 3, 1).reshape(-1, C)
        dx = bn_layer.backward(d_r)
        return dx.reshape(N, H, W, C).transpose(0, 3, 1, 2)
