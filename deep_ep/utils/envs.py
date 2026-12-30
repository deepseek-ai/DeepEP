import functools
import inspect
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

# noinspection PyUnresolvedReferences
import deep_ep._C as _C

from .. import comm


_local_rank = None
_local_seed = 0
_global_seed = 0


class EnvOverride:

    def __init__(self, envs: List[Tuple[str, str, bool]]):
        self.envs = {name: value for name, value, enable in envs if enable}

    def __enter__(self):
        self.original_values = {name: os.environ.get(name) for name in self.envs}
        os.environ.update(self.envs)
        return self

    def __exit__(self, *_):
        for name, value in self.original_values.items():
            if value is None:
                os.environ.pop(name)
            else:
                os.environ[name] = value


def init_seed(global_seed: int) -> None:
    """
    Initialize the random seed for reproducibility. The local seed is derived from the global seed plus rank.

    Arguments:
        global_seed: the global random seed.
    """
    global _local_seed, _global_seed
    _local_seed = global_seed + dist.get_rank()
    _global_seed = global_seed
    torch.manual_seed(_local_seed)
    random.seed(_local_seed)


def get_local_seed() -> int:
    """
    Get the local random seed.

    Returns:
        seed: the local random seed.
    """
    return _local_seed


def get_global_seed() -> int:
    """
    Get the global random seed.

    Returns:
        seed: the global random seed.
    """
    return _global_seed


def dist_print(s: str = '', once_in_node: bool = False) -> None:
    """
    Print a message from all ranks, or only from rank 0 of each node, followed by a barrier.

    Arguments:
        s: the message to print.
        once_in_node: if `True`, only the first local rank in each node prints.
    """
    global _local_rank
    assert _local_rank is not None
    if not once_in_node or _local_rank == 0:
        print(s + '\n', end='', flush=True)
    dist.barrier()


def init_dist(local_rank: int, num_local_ranks: int, seed: int = 0) -> Tuple[int, int, dist.ProcessGroup]:
    """
    Initialize the distributed environment with NCCL backend.

    Arguments:
        local_rank: the local rank index.
        num_local_ranks: the number of local ranks.
        seed: the global random seed.

    Returns:
        rank: the global rank index.
        world_size: the total number of ranks.
        group: the communication group.
    """
    # NOTES: you may rewrite this function with your own cluster settings
    # `init_dist` is only used by tests. Default tests to SL 1 to avoid affecting production traffic, which uses SL 3.
    os.environ.setdefault('NCCL_IB_SL', '1')
    os.environ.setdefault('EP_OVERRIDE_RDMA_SL', '1')

    ip = os.getenv('MASTER_ADDR', '127.0.0.1')
    port = int(os.getenv('MASTER_PORT', '8361'))
    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    node_rank = int(os.getenv('RANK', 0))

    # Set local rank
    global _local_rank
    _local_rank = local_rank

    sig = inspect.signature(dist.init_process_group)
    params = {
        'backend': 'nccl',
        'init_method': f'tcp://{ip}:{port}',
        'world_size': num_nodes * num_local_ranks,
        'rank': node_rank * num_local_ranks + local_rank,
    }
    if 'device_id' in sig.parameters:
        # noinspection PyTypeChecker
        params['device_id'] = torch.device(f'cuda:{local_rank}')
    dist.init_process_group(**params)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device('cuda')
    torch.cuda.set_device(local_rank)

    init_seed(seed)
    return dist.get_rank(), dist.get_world_size(), dist.new_group(list(range(num_local_ranks * num_nodes)))


def get_physical_domain_size(group: dist.ProcessGroup) -> Tuple[int, int]:
    """Return the physical RDMA and NVLink domain sizes."""
    return comm.get_physical_domain_size(group)


def get_logical_domain_size(group: dist.ProcessGroup, allow_hybrid_mode: bool = True) -> Tuple[int, int]:
    """Return the logical scaleout and scaleup domain sizes."""
    return comm.get_logical_domain_size(group, allow_hybrid_mode)


def check_nvlink_connections(group: dist.ProcessGroup) -> None:
    """
    Check NVLink connection between every pair of GPUs.

    Arguments:
        group: the communication group.
    """
    # Check NVLink connection
    # NOTES: some A100 PCIE GPUs only have pairwise NVLink connection, so that we can only use EP2
    # TODO: check all cases, all local-node GPUs in the group should be connected via NVLink
    if 'PCIE' in torch.cuda.get_device_name():
        assert group.size() <= 2, 'PCIe GPUs only have pairwise NVLink connections'

        # noinspection PyUnresolvedReferences
        import pynvml
        pynvml.nvmlInit()

        # noinspection PyTypeChecker
        devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7').strip(',').split(',')
        physical_device_idx = int(devices[torch.cuda.current_device()])
        physical_device_indices = [0, ] * group.size()
        dist.all_gather_object(physical_device_indices, physical_device_idx, group)

        # Check whether they are all connected via NVLink
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_indices]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i >= j:
                    continue
                status = pynvml.nvmlDeviceGetP2PStatus(handle, peer_handle, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)
                assert status == pynvml.NVML_P2P_STATUS_OK, \
                    f'GPU {physical_device_indices[i]} and GPU {physical_device_indices[j]} are not connected via NVLink'

        # Close NVML
        pynvml.nvmlShutdown()


def check_torch_deterministic() -> None:
    """
    Ensure PyTorch deterministic algorithms and fill_uninitialized_memory are not both enabled.
    When both are on, `torch.empty()` calls an initialization kernel that may overlap with communication streams,
    causing errors.
    """
    assert not (torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory)


@functools.lru_cache()
def get_sm_read_gbs() -> float:
    """Return the default per-SM HBM read bandwidth in GB/s."""
    # TODO: use architecture-specific values.
    return 180


@functools.lru_cache()
def get_sm_write_gbs() -> float:
    """Return the default per-SM HBM write bandwidth in GB/s."""
    # TODO: use architecture-specific values.
    return 45


@functools.lru_cache()
def get_nvlink_gbs(factor: float = 0.9) -> float:
    """
    Get the total NVLink bandwidth in GB/s, cached.

    Arguments:
        factor: the bandwidth efficiency factor.

    Returns:
        gbs: the total NVLink bandwidth in GB/s (0 if detection fails).
    """
    # noinspection PyBroadException
    try:
        result = subprocess.run(['nvidia-smi', 'nvlink', '-s'],
                                capture_output=True, text=True, check=True)
        output = result.stdout
        pattern = r'GPU \d+:.*?(?=^GPU \d+:|^$)'
        match = re.search(pattern, output, re.MULTILINE | re.DOTALL)
        assert match

        gpu_block = match.group(0)
        link_pattern = r'Link \d+:\s*([\d\.]+) GB/s'
        link_matches = re.findall(link_pattern, gpu_block)
        assert link_matches
        return sum(float(bw) for bw in link_matches) * factor
    except Exception as e:
        print(f'Failed to get NVLink connection speed: {e}')
        return 0


@functools.lru_cache()
def check_fast_rdma_atomic_support(nic_name: str = 'mlx5_0') -> bool:
    """
    Check whether the NIC supports fast RDMA atomic operations (MT4131 or newer).

    Arguments:
        nic_name: the NIC device name.

    Returns:
        supported: `True` if fast RDMA atomics are supported.
    """
    # noinspection PyBroadException
    try:
        result = subprocess.run(['ibstat'], capture_output=True, text=True, check=True)
        output = result.stdout
        pattern = rf"CA '{nic_name}'.*?CA type:\s*(\S+)"
        match = re.search(pattern, output, re.DOTALL)
        assert match
        return match.group(1) == 'MT4131'
    except Exception:
        return False


_INFINIBAND_CLASS = Path('/sys/class/infiniband')


def _ibstat_rates() -> Dict[str, float]:
    """Return the fastest active port rate per adapter in Gb/s."""
    try:
        output = subprocess.run(['ibstat'], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return {}

    rates = {}
    # Each ibstat header starts a new node, including switches and routers.
    nodes = re.split(r"^[ \t]*([^':\n]+) '([^'\n]+)'", output, flags=re.MULTILINE)
    for kind, name, body in zip(nodes[1::3], nodes[2::3], nodes[3::3]):
        if kind not in ('CA', 'iWARP RNIC'):
            continue
        for port in re.split(r'^\s*Port \d+:', body, flags=re.MULTILINE)[1:]:
            state = re.search(r'^[ \t]*State:[ \t]*(\S*)', port, re.MULTILINE)
            if state and state[1].lower() != 'active':
                continue
            match = re.search(r'^[ \t]*Rate:[ \t]*(\d+(?:\.\d+)?)(?:[ \t]+\(FDR10\))?[ \t]*$', port, re.MULTILINE)
            if match:
                rate = float(match[1])
                if rate > rates.get(name, 0):
                    rates[name] = rate
    return rates


def _sysfs_rate(device: Path) -> float:
    """Read a single active link rate in Gb/s, even on hosts without ibstat."""
    try:
        ports = list((device / 'ports').iterdir())
    except OSError:
        return 0

    rate = 0.0
    for port in ports:
        try:
            if (port / 'state').read_text().split(':', 1)[0].strip() != '4':  # IB_PORT_ACTIVE
                continue
            value = (port / 'rate').read_text()  # e.g. "400 Gb/sec (4X NDR)"
        except (OSError, UnicodeError):
            continue
        match = re.match(r'\s*(\d+(?:\.\d+)?)\s+Gb/sec(?:\s|$)', value)
        if match:
            rate = max(rate, float(match[1]))
    return rate


@functools.lru_cache()
def get_rdma_gbs(nic_name: Optional[str] = None) -> float:
    """
    Estimate the bandwidth of one RDMA link in GB/s, cached.

    Arguments:
        nic_name: restrict detection to this NIC. If omitted, prefer mlx5_0 and
            fall back to the fastest available active port on another NIC.

    Returns:
        gbs: the RDMA bandwidth in GB/s (0 if detection fails).
    """
    preferred = 'mlx5_0' if nic_name is None else nic_name
    if not preferred or '/' in preferred or preferred in ('.', '..') or '\x00' in preferred:
        raise ValueError(f'Invalid RDMA device name: {preferred!r}')

    rates = _ibstat_rates()
    rate = rates.get(preferred) or _sysfs_rate(_INFINIBAND_CLASS / preferred)
    if not rate and nic_name is None:
        # Some providers expose only sysfs devices, e.g. EFA's rdmap*.
        try:
            for device in _INFINIBAND_CLASS.iterdir():
                if device.name != preferred and device.name not in rates:
                    rates[device.name] = _sysfs_rate(device)
        except OSError:
            pass
        if rates:
            preferred, rate = max(rates.items(), key=lambda item: item[1])

    if not rate:
        print(f'Failed to get RDMA connection speed for {nic_name or "any NIC"} from ibstat or sysfs')
    elif os.environ.get('EP_BUFFER_DEBUG') == '1':
        print(f'RDMA bandwidth estimate: {preferred} at {rate} Gb/s')
    return rate / 8
