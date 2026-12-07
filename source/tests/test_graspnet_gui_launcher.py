import os
from pathlib import Path
import shlex
import subprocess
import unittest


class GraspNetGuiLauncherTests(unittest.TestCase):
    script=Path(__file__).resolve().parents[1]/'scripts/run_graspnet_sort_piper_gui.sh'

    def run_launcher(self,*arguments):
        env=dict(os.environ,HEADLESS='1',LIVESTREAM='2',DISPLAY=':77')
        return subprocess.run(['bash',str(self.script),'--print-command',*arguments],
            capture_output=True,text=True,env=env,timeout=5)

    def test_pure_grasp_command_keeps_scaled_scene_and_has_no_push_flags(self):
        result=self.run_launcher();self.assertEqual(result.returncode,0,result.stderr)
        command=shlex.split(result.stdout)
        self.assertEqual(command[command.index('--parcel-scale')+1],'.8')
        self.assertEqual(command[command.index('--livestream')+1],'0')
        self.assertNotIn('--headless',command)
        self.assertNotIn('--parcel-reposition',command)
        self.assertNotIn('--parcel-edge-push',command)
        self.assertIn('--hold-gui-after-run',command)

    def test_push_cannot_be_accidentally_reenabled(self):
        for flag in ('--parcel-reposition','--parcel-edge-push','--parcel-edge-access',
                '--parcel-reposition=true','--parcel-edge-push=true','--headless'):
            with self.subTest(flag=flag):
                result=self.run_launcher(flag);self.assertEqual(result.returncode,2)
                self.assertIn('Pure-grasp GUI disallows',result.stderr)

    def test_regular_arguments_are_forwarded(self):
        result=self.run_launcher('--seed','123','--max-picks','1')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(shlex.split(result.stdout)[-4:],['--seed','123','--max-picks','1'])
