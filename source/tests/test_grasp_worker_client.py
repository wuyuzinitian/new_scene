import io
import json
import queue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from isaaclab_pipeline.grasp_worker_client import GraspWorker,process_launch_spec
from isaaclab_pipeline.perception_client import PerceptionWorkerClient,PREFIX


class SharedPerceptionClientTests(unittest.TestCase):
    def client(self):
        client=GraspWorker.__new__(GraspWorker)
        client.request_timeout=.01;client.output_queue=queue.Queue()
        client.process=SimpleNamespace(stdin=io.StringIO(),poll=lambda:None)
        client.start=Mock()
        return client

    def test_transport_deadlines_and_single_restart_are_inherited_not_reimplemented(self):
        for method in ('_read','receive','submit'):
            self.assertIs(getattr(GraspWorker,method),getattr(PerceptionWorkerClient,method))
        client=self.client()
        def restart():client.output_queue.put(PREFIX+json.dumps(dict(id='frame',ok=True)))
        client.start.side_effect=restart
        self.assertTrue(client.request(dict(id='frame',timeout=.01))['ok'])
        client.start.assert_called_once()
        self.assertEqual(len(client.process.stdin.getvalue().splitlines()),2)

    def test_second_transport_failure_is_not_retried_indefinitely(self):
        client=self.client()
        with self.assertRaises(TimeoutError):client.request(dict(id='frame',timeout=0))
        client.start.assert_called_once()

    def test_explicit_no_retry_preserves_the_source_client_interface(self):
        client=self.client()
        with self.assertRaises(TimeoutError):client.request(dict(id='frame',timeout=0),retry=False)
        client.start.assert_not_called()

    def test_model_error_does_not_restart_an_otherwise_healthy_worker(self):
        client=self.client();client.output_queue.put(PREFIX+json.dumps(dict(id='frame',ok=False,error='no mask')))
        with self.assertRaisesRegex(RuntimeError,'no mask'):client.request(dict(id='frame'))
        client.start.assert_not_called()

    def test_protocol_adapter_keeps_source_reader_and_logs_non_protocol_output(self):
        client=self.client();client.log=io.StringIO()
        client.process.stdout=io.StringIO('startup log\nGRASP_JSON:{"type":"ready"}\n')
        client._pump_output()
        self.assertEqual(client._read(1.)['type'],'ready')
        self.assertIn('startup log',client.log.getvalue())

    def test_cpu_command_and_environment_follow_piper_policy(self):
        env=dict(DIFFUSION_SUCTION_CPUSET='16-31',DIFFUSION_SUCTION_NICE='5',
            DIFFUSION_SUCTION_CPU_THREADS='4',OPENBLAS_NUM_THREADS='2')
        with patch('isaaclab_pipeline.grasp_worker_client.shutil.which',return_value='/bin/available'):
            command,actual,report=process_launch_spec(['python','-m','model'],env)
        self.assertEqual(command,['nice','-n','5','taskset','--cpu-list','16-31','python','-m','model'])
        self.assertEqual(actual['OMP_NUM_THREADS'],'4');self.assertEqual(actual['OPENBLAS_NUM_THREADS'],'2')
        self.assertEqual(report,dict(cpu_set='16-31',nice=5,cpu_threads=4))


if __name__=='__main__':unittest.main()
