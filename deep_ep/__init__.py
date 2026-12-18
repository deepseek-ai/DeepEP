import filecmp
import glob
import os
import torch

from .utils.find_pkgs import find_nccl_root

# Set some default environment provided at setup
try:
    # noinspection PyUnresolvedReferences
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass


def check_nccl_so():
    """
    Verify that the NCCL library loaded at runtime matches the linked version.
    Aborts if duplicate NCCL libraries are found or if versions mismatch.
    """
    if int(os.environ.get('EP_SUPPRESS_NCCL_CHECK', 0)):
        return

    # PyTorch may load another NCCL library, which is different to the linked one
    with open('/proc/self/maps', 'r') as f:
        loaded_nccl_so = None
        for line in f:
            if 'libnccl' not in line:
                continue
            # `/proc/self/maps` has six columns; only the last one is the pathname.
            # It can contain spaces, so splitting the whole line on spaces would
            # truncate it. A mapped file that was replaced or removed is suffixed
            # with " (deleted)".
            so = line.rstrip('\n').split(maxsplit=5)[-1]
            if so.endswith(' (deleted)'):
                so = so[:-len(' (deleted)')]
                raise AssertionError(
                    f'The NCCL library mapped as {so} was replaced or removed '
                    f'while it was still mapped (shown as "(deleted)" in '
                    f'/proc/self/maps). This usually means the NCCL library changed '
                    f'underneath a running process (e.g. a concurrent pip install). '
                    f'Restart with a stable NCCL installation instead of mutating a '
                    f'live environment.'
                )
            loaded_nccl_so = so if loaded_nccl_so is None else loaded_nccl_so
            assert so == loaded_nccl_so, f'Duplicate NCCL runtime found in the current system: {so} and {loaded_nccl_so}'
    linked_nccl_so_candidates = sorted(glob.glob(f'{find_nccl_root()}/lib/libnccl.so*'))
    assert linked_nccl_so_candidates, f'No libnccl.so found in {find_nccl_root()}/lib/'
    linked_nccl_so = linked_nccl_so_candidates[0]

    # So checking binary-level equalness is necessary
    # noinspection PyTypeChecker
    assert filecmp.cmp(loaded_nccl_so, linked_nccl_so, shallow=False), \
        (f'Invalid NCCL versions: {loaded_nccl_so} (loaded) v.s. {linked_nccl_so} (expected), '
         f'please contact Chenggang or Shangyan to upgrade PyTorch NCCL version')


def init_jit():
    """
    Initialize the JIT compilation runtime.
    """
    # noinspection PyUnresolvedReferences
    import deep_ep._C as _C
    library_root_path = os.path.dirname(os.path.abspath(__file__))
    _C.init_jit(library_root_path, find_nccl_root())


# Run initialization
check_nccl_so()
init_jit()


# Import APIs after initialization
from . import comm
from .comm import destroy_all_managed_nccl_comm, get_physical_domain_size, get_logical_domain_size
from .buffers.allocator import BufferAllocator
from .buffers.base import BufferBase
from .buffers.ep import EPBuffer, EPHandle
from .buffers.engram import EngramBuffer
from .buffers.bucket import BucketBuffer, BucketSession
from .buffers.pp import PPBuffer
# noinspection PyUnresolvedReferences
from .utils.event import EventOverlap, EventHandle

# noinspection PyUnresolvedReferences
from deep_ep._C import (
    get_num_allocation_alignment,
    get_num_rdma_alignment,
    get_num_tma_alignment,
    topk_idx_t,
)

__version__ = '2.6.0'
