# Licensed under the MIT License, see LICENSE for details.
"""Torch implementation of the Soft-DTW algorithm. Include separate modules for
CPU and GPU computation and a dedicated module for distance functions.
"""
__version__ = '0.0.5'

import torch
import torch.nn.utils.rnn as rnn
from typing import Callable, Union, Tuple

from .sdtw_cuda import DEFAULT_MAX_THREADS_PER_BLOCK, SoftDTWcuda
from .sdtw_cpu import SoftDTWcpu
from .distance import pairwise_l2_squared

T = torch.Tensor
PS = rnn.PackedSequence

class SoftDTW(torch.nn.Module):
    """Torch implementation of the Soft-DTW algorithm.
    """
    def __init__(
        self,
        gamma: float = 1.0,
        dist_func: Callable = None,
        use_cuda: bool = True,
        bandwidth: int = None,
        max_threads_per_block: int = DEFAULT_MAX_THREADS_PER_BLOCK,
        batch_chunk_size: int = None,
        ):
        """
        Args:
            gamma (float): Regularization parameter, lower is less smoothed (closer to true DTW).
            dist_func (func): Distance function used in pointwise computation, default to L2 squared.
            use_cuda (bool): Flag to use GPU, default to True.
            bandwidth (int): Sakoe-Chiba type bandwith parameter, default to 0.
            max_threads_per_block (int): CUDA launch width cap used for diagonal tiling.
            batch_chunk_size (int): Optional batch chunking for the CUDA path.
        """
        super(SoftDTW, self).__init__()
        self.gamma = gamma
        self.bandwidth = 0 if bandwidth is None else float(bandwidth)
        self.dist_func = dist_func if dist_func is not None else pairwise_l2_squared
        self.use_cuda = use_cuda
        self.max_threads_per_block = int(max_threads_per_block)
        self.batch_chunk_size = None if batch_chunk_size is None else int(batch_chunk_size)
        self.dtw_func = SoftDTWcuda.apply if use_cuda else SoftDTWcpu.apply

    def _apply_dtw(self, D: T, lengths: T):
        if self.use_cuda:
            return self.dtw_func(
                D,
                lengths,
                self.gamma,
                self.bandwidth,
                self.max_threads_per_block,
            )
        return self.dtw_func(D, lengths, self.gamma, self.bandwidth)

    def forward(self, X: Union[T, PS], Y: Union[T, PS]):
        """Compute the soft-DTW value between X and Y.

        Args:
            X (tensor or PackedSequence): input of size batch_size x seq_len_x x dims
            Y (tensor or PackedSequence): input of size batch_size x seq_len_y x dims

        Returns:
            The soft-DTW distance between X and Y of size batch_size.
        """
        X, Y, XY_lengths = _prepare_input(X, Y)

        if self.use_cuda and self.batch_chunk_size is not None and X.shape[0] > self.batch_chunk_size:
            outputs = []
            for start in range(0, X.shape[0], self.batch_chunk_size):
                end = start + self.batch_chunk_size
                XY_D = self.dist_func(X[start:end], Y[start:end])
                outputs.append(self._apply_dtw(XY_D, XY_lengths[start:end]))
            dtw = torch.cat(outputs, dim=0)
        else:
            XY_D = self.dist_func(X, Y)
            dtw = self._apply_dtw(XY_D, XY_lengths)

        return dtw


def _prepare_input(x: Union[T, PS], y: Union[T, PS]) -> Tuple[T, T, T]:
    """Prepare the inputs. PackedSequences are unpacked. The lengths of
    individual sequences in x and y are returned as a staked array of shape
    (batchx2). Batch size and outer dimension of x and y must be the same.
    """
    x, x_len = _unpack_sequence(x)
    y, y_len = _unpack_sequence(y)
    xy_len = torch.stack([x_len, y_len]).T.to(x.device)

    bx, _, dx = x.shape
    by, _, dy = y.shape
    assert (bx == by) and (dx == dy)

    return x, y, xy_len

def _unpack_sequence(x: Union[T, PS]) -> Tuple[T, T]:
    """Return an unpacked sequence and lengths of subsequences.
    """
    if isinstance(x, rnn.PackedSequence):
        x, x_len = rnn.pad_packed_sequence(x, batch_first=True)
    else:
        u, v = x.shape[:2]
        x_len = torch.tensor([v]).expand(u)
    return x, x_len
