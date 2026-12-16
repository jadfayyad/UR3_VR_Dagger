from argparse import Namespace
import contextlib,io,json
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
from synthetic_capture import make_bag
from test_dagger_export import mixed_bag
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bag_dataset as base
import merge_gripper_v3
import merge_dagger
import export_dagger


class MergeTests(unittest.TestCase):
    def test_new_dataset_preserves_original_holdout_and_refuses_incomplete_exports(self):
        with tempfile.TemporaryDirectory(prefix='dagger-merge-') as tmp,contextlib.redirect_stdout(io.StringIO()):
            p=Path(tmp);source_dir=p/'demonstrations';source_dir.mkdir()
            for n in [1,2]:
                raw=p/f'raw{n}';raw.mkdir();make_bag(raw,'measured_gripper')
                base.convert(Namespace(path=raw,root=source_dir/f'demo{n}',task=None,repo_id='local/test',
                    fps=30,max_age=.15,initial_gripper=None,min_frames=8,images=True,
                    include_gripper_state=True,include_command_rejections=False,action_source='actual_next',action_offset_frames=1))
            baseline=p/'baseline'
            with patch.object(sys,'argv',['merge','--source',str(source_dir),'--root',str(baseline),'--validation-demos','2']):
                merge_gripper_v3.main()
            raw=mixed_bag(p);corrections=p/'corrections'
            export_dagger.export(Namespace(path=raw,root=corrections,inspect=False,fps=30,max_age=.15,min_frames=4,images=True,pause_policy='exclude'))
            output=p/'combined';args=Namespace(demonstrations=baseline,corrections=[corrections],root=output)
            result=merge_dagger.merge(args)
            self.assertEqual(result['total_episodes'],6);self.assertEqual(result['validation_episode_indices'],[5])
            self.assertEqual(result['validation_demos'],['demo2']);self.assertEqual(result['sources'][-1],str((source_dir/'demo2').resolve()))
            self.assertEqual(len(result['train_demos']),5);self.assertTrue((baseline/'merge_provenance.json').exists())
            with self.assertRaisesRegex(ValueError,'output exists'):merge_dagger.merge(args)
            manifest=corrections/'dagger_export.json';v=json.loads(manifest.read_text());v['complete']=False;manifest.write_text(json.dumps(v));args.root=p/'invalid'
            with self.assertRaisesRegex(ValueError,'incomplete correction export'):merge_dagger.merge(args)
            self.assertFalse(args.root.exists())

if __name__=='__main__':unittest.main()
