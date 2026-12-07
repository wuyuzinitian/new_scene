from pathlib import Path
import shlex
import subprocess
import unittest


SCRIPT=Path(__file__).resolve().parents[1]/'scripts/run_grasp_sort_piper_gui.sh'


class GuiBaselineLauncher(unittest.TestCase):
    def test_historical_demo_has_explicit_old_strategy_and_mount(self):
        script=SCRIPT.with_name('run_grasp_sort_piper_historical3_gui.sh')
        result=subprocess.run(['bash',str(script),'--print-command'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        command=shlex.split(result.stdout)
        self.assertEqual(command[command.index('--grasp-candidate-policy')+1],'historical-full')
        self.assertEqual(command[command.index('--grasp-input-mode')+1],'official-full')
        start=command.index('--robot-base-offset-world')+1
        self.assertEqual(list(map(float,command[start:start+3])),[-.10,.155,.14])
        self.assertIn('--parcel-reposition',command)
        self.assertEqual(command[command.index('--max-picks')+1],'3')
        self.assertNotIn('--headless',command)

    def launch(self,*args):
        return subprocess.run(['bash',str(SCRIPT),'--print-command',*args],
            text=True,capture_output=True,check=False)

    def test_launch_retains_early_hints_without_experimental_precommit_or_grid(self):
        result=self.launch();self.assertEqual(result.returncode,0,result.stderr)
        command=shlex.split(result.stdout)
        self.assertIn('--piper-loaded-route-hints',command)
        self.assertIn('--enable_cameras',command)
        self.assertIn('--hold-gui-after-run',command)
        self.assertEqual(command[command.index('--jaw-release-search')+1],'fixed')
        self.assertEqual(command[command.index('--piper-profile')+1],'source')
        self.assertEqual(float(command[command.index('--parcel-scale')+1]),1.)
        for option in ('--piper-precommit-delivery','--piper-refine-precommit','--headless',
                '--disable-next-pick-planning','--no-piper-loaded-route-hints',
                '--parcel-reposition','--parcel-edge-push'):
            self.assertNotIn(option,command)

    def test_conflicting_experiment_flags_are_rejected_before_starting_isaac(self):
        for args in (('--piper-precommit-delivery',),('--piper-refine-precommit',),
                ('--jaw-release-search','grid'),('--jaw-release-search=grid',),
                ('--headless',),('--disable-next-pick-planning',),('--no-piper-loaded-route-hints',)):
            with self.subTest(args=args):
                result=self.launch(*args)
                self.assertEqual(result.returncode,2)
                self.assertEqual(result.stdout,'')

    def test_restored_native_size_and_original_mount(self):
        result=self.launch();self.assertEqual(result.returncode,0,result.stderr)
        command=shlex.split(result.stdout)
        start=command.index('--robot-base-offset-world')+1
        self.assertEqual([float(value) for value in command[start:start+3]],[-.05,.105,.15])
        self.assertEqual(float(command[command.index('--parcel-scale')+1]),1.)

    def test_explicit_output_is_forwarded_without_losing_spaces(self):
        result=self.launch('--out-dir','/tmp/GUI test')
        command=shlex.split(result.stdout)
        self.assertEqual(command[-2:],['--out-dir','/tmp/GUI test'])


if __name__=='__main__':unittest.main()
