import unittest
from unittest.mock import Mock

from experiments.paired_action_hypotheses_v1 import server
from experiments.paired_action_hypotheses_v1.core import ContractError


class GpuSharingTests(unittest.TestCase):
    def test_prelaunch_shared_card_selected_by_free_memory(self):
        gpu = Mock()
        gpu.smi.return_value = ('0, RTX 4090, GPU-A, bus0, 22528, 45, Default\n'
                                '1, RTX 4090, GPU-B, bus1, 22600, 45, Default')
        inventory = server.cards(gpu)
        self.assertEqual(server.select_card(inventory), 1)
        boundary=dict(inventory[0], **{'memory.free':'10240','temperature.gpu':'81'})
        self.assertEqual(server.select_card({0:boundary}), 0)
        server.check_card(inventory[0], boundary, prelaunch=True)
        with self.assertRaises(ContractError):
            server.check_card(inventory[0], dict(boundary, **{'memory.free':'10239'}), prelaunch=True)
        gpu.smi.assert_called_once()

    def test_worker_memory_does_not_include_other_processes(self):
        card = {'name':'RTX 4090', 'uuid':'GPU-A', 'pci.bus_id':'bus0', 'compute_mode':'Default',
                'temperature.gpu':'35', 'memory.free':'15925'}
        gpu = Mock()
        for outsiders in ('', '\nGPU-A, 777, 687', '\nGPU-A, 998, [N/A]', '\nGPU-B, 12, 4000'):
            gpu.smi.return_value = 'GPU-A, 12, 6262' + outsiders
            measured = server.own_memory(gpu, 'GPU-A', {12})
            self.assertEqual(measured, 6262)
            server.check_card(card, dict(card, **{'memory.free':'512'}))
        gpu.smi.side_effect = OSError('per-process telemetry unavailable')
        self.assertEqual(server.own_memory(gpu, 'GPU-A', {12}), 0)

    def test_device_identity_and_readable_initial_memory(self):
        card = {'name':'RTX 4090', 'uuid':'GPU-A', 'pci.bus_id':'bus0', 'compute_mode':'Default',
                'temperature.gpu':'35', 'memory.free':'23000'}
        for field, value in [('uuid','GPU-B'), ('pci.bus_id','bus1'), ('memory.free','N/A')]:
            with self.subTest(field=field), self.assertRaises(ContractError):
                server.check_card(card, dict(card, **{field:value}), prelaunch=True)
