import subprocess
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deep_ep.utils import envs


class TestRdmaBandwidth(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(envs, '_INFINIBAND_CLASS', self.root))
        self.ibstat = stack.enter_context(patch.object(envs.subprocess, 'run'))
        self.ibstat.return_value.stdout = ''
        envs.get_rdma_gbs.cache_clear()
        self.addCleanup(envs.get_rdma_gbs.cache_clear)

    def port(self, number, rate, state='4: ACTIVE', nic='mlx5_0'):
        port = self.root / nic / 'ports' / str(number)
        port.mkdir(parents=True)
        for field, value in [('state', state), ('rate', rate)]:
            if value is not None:
                (port / field).write_text(value + '\n')

    def test_sysfs_fallback_and_cache(self):
        self.port(1, '400 Gb/sec (4X NDR)')
        failures = [(FileNotFoundError, ''), (subprocess.CalledProcessError(1, ['ibstat']), ''),
                    (None, ''), (None, 'bad output'), (None, "CA 'mlx5_0'\n Port 1:\n Rate: 0\n")]
        for error, output in failures:
            with self.subTest(error=error, output=output):
                envs.get_rdma_gbs.cache_clear()
                self.ibstat.reset_mock()
                self.ibstat.side_effect = error
                self.ibstat.return_value.stdout = output
                self.assertEqual(envs.get_rdma_gbs(), 50)
                self.assertEqual(envs.get_rdma_gbs(), 50)
                self.ibstat.assert_called_once()

    def test_ibstat_adapter_and_port_boundaries(self):
        self.port(1, '400 Gb/sec', nic='mlx5_3')
        self.ibstat.return_value.stdout = (
            "CA 'mlx5_3'\n Port 1:\n State: Down\n Rate: 800\n Port 2:\n State: Active\n Rate: 40 (FDR10)\n"
            "CA 'mlx5_1'\n Port 1:\n State: Down\n"
            "Switch 'sw0'\n Port 1:\n State: Active\n Rate: 800\n"
            "iWARP RNIC 'nic1'\n Port 1:\n State: Active\n Rate: 100\n"
            "CA 'mlx5_2'\n Port 1:\n Rate: 2.5\n")
        self.assertEqual(envs.get_rdma_gbs(), 12.5)
        self.assertEqual(envs.get_rdma_gbs('mlx5_1'), 0)
        self.assertEqual(envs.get_rdma_gbs('mlx5_2'), 0.3125)
        self.assertEqual(envs.get_rdma_gbs('mlx5_3'), 5)

    def test_prefer_default_device_even_when_slower(self):
        self.port(1, '2.5 Gb/sec (1X SDR)')
        self.port(1, '800 Gb/sec', nic='mlx5_2')
        self.ibstat.return_value.stdout = "CA 'mlx5_1'\n Port 1:\n Rate: 400\n"
        self.assertEqual(envs.get_rdma_gbs(), 0.3125)

    def test_only_automatic_selection_can_switch_devices(self):
        self.port(1, '800 Gb/sec', '1: DOWN')
        for number, rate in enumerate(('400 MB/sec', '0 Gb/sec', 'unknown'), 2):
            self.port(number, rate)
        self.port(1, '100 Gb/sec', nic='rdmap0s6')
        self.port(1, '400 Gb/sec', nic='rdmap0s7')
        self.assertEqual(envs.get_rdma_gbs(), 50)
        self.assertEqual(envs.get_rdma_gbs('mlx5_0'), 0)
        self.assertEqual(envs.get_rdma_gbs('rdmap0s6'), 12.5)

    def test_fastest_readable_active_port(self):
        self.port(1, None)
        self.port(2, '800 Gb/sec', None)
        self.port(3, '800 Gb/sec', '3: ARMED')
        self.port(4, '100 Gb/sec')
        self.port(5, '400 Gb/sec')
        self.assertEqual(envs.get_rdma_gbs(), 50)

    def test_no_probes_available(self):
        self.root.rmdir()
        self.ibstat.side_effect = FileNotFoundError
        self.assertEqual(envs.get_rdma_gbs(), 0)

    def test_invalid_device_name(self):
        for name in ('', '.', '..', '/tmp', 'mlx5_0/../mlx5_1', 'bad\x00name'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                envs.get_rdma_gbs(name)
        self.ibstat.assert_not_called()
