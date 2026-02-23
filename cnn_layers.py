import numpy as np


def im2col(x, kh, kw, stride=1, pad=0):
    N, C, H, W = x.shape
    x_pad = np.pad(x, ((0,), (0,), (pad,), (pad,)), mode='constant')
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    col = np.zeros((N, C, kh, kw, out_h, out_w), dtype=x.dtype)
    for j in range(kh):
        j_max = j + stride * out_h
        for i in range(kw):
            i_max = i + stride * out_w
            col[:, :, j, i, :, :] = x_pad[:, :, j:j_max:stride, i:i_max:stride]
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return col, out_h, out_w


def col2im(col, x_shape, kh, kw, stride=1, pad=0):
    N, C, H, W = x_shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    col = col.reshape(N, out_h, out_w, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    x_pad = np.zeros((N, C, H + 2 * pad + stride - 1, W + 2 * pad + stride - 1), dtype=col.dtype)
    for j in range(kh):
        j_max = j + stride * out_h
        for i in range(kw):
            i_max = i + stride * out_w
            x_pad[:, :, j:j_max:stride, i:i_max:stride] += col[:, :, j, i, :, :]
    if pad == 0:
        return x_pad[:, :, :H, :W]
    return x_pad[:, :, pad:pad + H, pad:pad + W]


class ConvLayer:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, pad=0):
        self.in_ch = in_channels
        self.out_ch = out_channels
        self.kh = self.kw = kernel_size
        self.stride = stride
        self.pad = pad
        fan_in = in_channels * kernel_size * kernel_size
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(out_channels)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
        self._cache = {}

    def forward(self, x):
        N, C, H, W = x.shape
        col, out_h, out_w = im2col(x, self.kh, self.kw, self.stride, self.pad)
        W_col = self.W.reshape(self.out_ch, -1)
        out = col @ W_col.T + self.b
        out = out.reshape(N, out_h, out_w, self.out_ch).transpose(0, 3, 1, 2)
        self._cache = {'x': x, 'col': col, 'out_h': out_h, 'out_w': out_w}
        return out

    def backward(self, d_out):
        x = self._cache['x']
        col = self._cache['col']
        d_out_r = d_out.transpose(0, 2, 3, 1).reshape(-1, self.out_ch)
        self.db = d_out_r.sum(axis=0)
        self.dW = (col.T @ d_out_r).T.reshape(self.W.shape)
        W_col = self.W.reshape(self.out_ch, -1)
        d_col = d_out_r @ W_col
        return col2im(d_col, x.shape, self.kh, self.kw, self.stride, self.pad)

    def update(self, lr, momentum=0.9, weight_decay=1e-4):
        self.dW += weight_decay * self.W
        self.vW = momentum * self.vW - lr * self.dW
        self.vb = momentum * self.vb - lr * self.db
        self.W += self.vW
        self.b += self.vb


class MaxPoolLayer:
    def __init__(self, pool_size=2, stride=None):
        self.ph = self.pw = pool_size
        self.stride = stride if stride is not None else pool_size
        self._cache = {}

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H - self.ph) // self.stride + 1
        out_w = (W - self.pw) // self.stride + 1
        x_r = x.reshape(N * C, 1, H, W)
        col, _, _ = im2col(x_r, self.ph, self.pw, stride=self.stride, pad=0)
        col = col.reshape(N * C * out_h * out_w, self.ph * self.pw)
        arg_max = np.argmax(col, axis=1)
        out = col[np.arange(col.shape[0]), arg_max].reshape(N, C, out_h, out_w)
        self._cache = {'x': x, 'arg_max': arg_max, 'out_h': out_h, 'out_w': out_w}
        return out

    def backward(self, d_out):
        x = self._cache['x']
        arg_max = self._cache['arg_max']
        out_h = self._cache['out_h']
        out_w = self._cache['out_w']
        N, C, H, W = x.shape
        d_col = np.zeros((N * C * out_h * out_w, self.ph * self.pw))
        d_col[np.arange(d_col.shape[0]), arg_max] = d_out.reshape(-1)
        d_x = col2im(d_col, (N * C, 1, H, W), self.ph, self.pw, stride=self.stride, pad=0)
        return d_x.reshape(N, C, H, W)


class ReLULayer:
    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, d_out):
        return d_out * self._mask


class FlattenLayer:
    def __init__(self):
        self._shape = None

    def forward(self, x):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, d_out):
        return d_out.reshape(self._shape)


class FCLayer:
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, d_out):
        self.dW = self._x.T @ d_out
        self.db = d_out.sum(axis=0)
        return d_out @ self.W.T

    def update(self, lr, momentum=0.9, weight_decay=1e-4):
        self.dW += weight_decay * self.W
        self.vW = momentum * self.vW - lr * self.dW
        self.vb = momentum * self.vb - lr * self.db
        self.W += self.vW
        self.b += self.vb


class BatchNormLayer:
    def __init__(self, num_features, eps=1e-5, momentum=0.9):
        self.eps = eps
        self.momentum = momentum
        self.gamma = np.ones(num_features)
        self.beta = np.zeros(num_features)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.vgamma = np.zeros_like(self.gamma)
        self.vbeta = np.zeros_like(self.beta)
        self._cache = {}
        self.training = True

    def forward(self, x):
        if self.training:
            mu = x.mean(axis=0)
            var = x.var(axis=0)
            x_norm = (x - mu) / np.sqrt(var + self.eps)
            out = self.gamma * x_norm + self.beta
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
            self._cache = {'x': x, 'mu': mu, 'var': var, 'x_norm': x_norm}
        else:
            x_norm = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
            out = self.gamma * x_norm + self.beta
        return out

    def backward(self, d_out):
        x = self._cache['x']
        mu = self._cache['mu']
        var = self._cache['var']
        x_norm = self._cache['x_norm']
        N = x.shape[0]
        self.dgamma = (d_out * x_norm).sum(axis=0)
        self.dbeta = d_out.sum(axis=0)
        dx_norm = d_out * self.gamma
        dvar = (dx_norm * (x - mu) * -0.5 * (var + self.eps) ** -1.5).sum(axis=0)
        dmu = (dx_norm * -1 / np.sqrt(var + self.eps)).sum(axis=0) + dvar * (-2 * (x - mu)).mean(axis=0)
        return dx_norm / np.sqrt(var + self.eps) + dvar * 2 * (x - mu) / N + dmu / N

    def update(self, lr, momentum=0.9, weight_decay=0):
        self.vgamma = momentum * self.vgamma - lr * self.dgamma
        self.vbeta = momentum * self.vbeta - lr * self.dbeta
        self.gamma += self.vgamma
        self.beta += self.vbeta


class DropoutLayer:
    def __init__(self, rate=0.5):
        self.rate = rate
        self._mask = None
        self.training = True

    def forward(self, x):
        if self.training:
            self._mask = (np.random.rand(*x.shape) > self.rate) / (1.0 - self.rate)
            return x * self._mask
        return x

    def backward(self, d_out):
        return d_out * self._mask if self.training else d_out


class SoftmaxCrossEntropyLoss:
    def __init__(self):
        self._probs = None
        self._labels = None

    def forward(self, logits, labels):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        N = logits.shape[0]
        loss = -np.log(probs[np.arange(N), labels] + 1e-12).mean()
        self._probs = probs
        self._labels = labels
        return loss

    def backward(self):
        N = self._probs.shape[0]
        d = self._probs.copy()
        d[np.arange(N), self._labels] -= 1.0
        return d / N

    def predict(self, logits):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        return probs, np.argmax(probs, axis=1)
