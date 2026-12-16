"""Evaluate sampled policy actions on recorded images/state. Does not connect to ROS."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import DDPMScheduler, DDIMScheduler
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot_robot_ur3.protocol import rotation6d_to_quaternion


def angle_deg(a,b):
    qa,qb=rotation6d_to_quaternion(np.asarray(a).tolist()),rotation6d_to_quaternion(np.asarray(b).tolist())
    return math.degrees(2*math.acos(min(1.,abs(sum(x*y for x,y in zip(qa,qb))))))


def summarize(rows):
    result={}
    for sampler in sorted({r['sampler'] for r in rows}):
        result[sampler]={}
        for split in ('train','val'):
            selected=[r for r in rows if r['sampler']==sampler and r['split']==split]
            group={'contexts':len(selected),'raw_predictions_outside_workspace':sum(r['outside_workspace'] for r in selected)}
            for name in ('dataset_action','actual_next'):
                group[name]={}
                if selected and 'predicted_gripper' in selected[0][name]:
                    predicted=np.concatenate([r[name]['predicted_gripper'] for r in selected])
                    truth=np.concatenate([r[name]['target_gripper'] for r in selected])
                    opened,closed=truth<=.1,truth>=.9
                    group[name]['gripper_diagnostics']={
                        'open_targets':int(opened.sum()), 'closed_targets':int(closed.sum()),
                        'mean_prediction_on_open':float(predicted[opened].mean()) if opened.any() else None,
                        'mean_prediction_on_closed':float(predicted[closed].mean()) if closed.any() else None,
                        'false_close_on_open_gt_half':int(((predicted>.5)&opened).sum()),
                        'false_close_on_open_gt_09':int(((predicted>=.9)&opened).sum()),
                        'predicted_open_on_open':int(((predicted<=.1)&opened).sum()),
                        'predicted_closed_on_closed':int(((predicted>=.9)&closed).sum())}
                for metric in ('first_position_error_cm','first_angle_error_deg','chunk_position_error_cm','chunk_angle_error_deg','gripper_mae'):
                    v=np.concatenate([np.atleast_1d(r[name][metric]) for r in selected])
                    group[name][metric]={'mean':float(v.mean()),'median':float(np.median(v)),'p90':float(np.quantile(v,.9)),'max':float(v.max())}
            result[sampler][split]=group
    return result


def hold_baseline(rows, episodes, states, actions, count):
    bounds={int(e['episode_index']):(int(e['dataset_from_index']),int(e['dataset_to_index'])) for e in episodes}
    unique={(r['episode'],r['frame'],r['split']) for r in rows}
    result={}
    for split in ('train','val'):
        result[split]={}
        for ref in ('dataset_action','actual_next'):
            first,chunk=[],[]
            for ep,frame,group in unique:
                if group!=split:continue
                start,end=bounds[ep];index=start+frame
                indices=np.minimum(index+np.arange(count),end-1)
                truth=actions[indices,:3] if ref=='dataset_action' else states[np.minimum(indices+1,end-1),6:9]
                errors=np.linalg.norm(truth-states[index,6:9],axis=1)*100
                first.append(float(errors[0]));chunk.extend(errors.tolist())
            result[split][ref]={'first_position_error_cm_mean':float(np.mean(first)),
                                'chunk_position_error_cm_mean':float(np.mean(chunk))}
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('data/lerobot/ur3_all'))
    ap.add_argument('--repo-id',default='local/ur3-all')
    ap.add_argument('--policy',type=Path,default=Path('outputs/train/diffusion_ur3_v1/checkpoints/last/pretrained_model'))
    ap.add_argument('--output',type=Path,default=Path('outputs/eval/diffusion_ur3_v1_offline.json'))
    ap.add_argument('--samples-per-episode',type=int,default=4)
    args=ap.parse_args()
    if args.samples_per_episode<1:ap.error('samples-per-episode must be positive')
    if args.output.exists():ap.error('output exists; choose a new report path')
    config=DiffusionConfig.from_pretrained(args.policy)
    meta=LeRobotDatasetMetadata(args.repo_id,root=args.root)
    ds=LeRobotDataset(args.repo_id,root=args.root,delta_timestamps=resolve_delta_timestamps(config,meta),video_backend='pyav')
    import pandas as pd
    data=pd.concat([pq.read_table(p).to_pandas() for p in sorted((args.root/'data').rglob('*.parquet'))],ignore_index=True)
    states=np.stack(data['observation.state']); actions=np.stack(data.action)
    episodes=list(meta.episodes)
    # Reproduce the installed LeRobot split: last ceil(task episodes * eval_split) per task.
    train_cfg=json.loads((args.policy/'train_config.json').read_text())
    by_task={}
    for row in episodes:by_task.setdefault(tuple(row['tasks']),[]).append(int(row['episode_index']))
    val=set()
    for group in by_task.values():
        count=math.ceil(len(group)*train_cfg['dataset']['eval_split'])
        if count:val.update(group[-count:])
    policy=DiffusionPolicy.from_pretrained(args.policy,config=config).cuda().eval()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    pre,post=make_pre_post_processors(policy_cfg=config,pretrained_path=args.policy,
                                    preprocessor_overrides={'device_processor':{'device':'cuda'}})
    rows=[]
    with torch.inference_mode():
        for ep in episodes:
            number=int(ep['episode_index']); start,end=int(ep['dataset_from_index']),int(ep['dataset_to_index'])
            length=end-start
            local=np.unique(np.linspace(2,max(2,length-config.n_action_steps-2),args.samples_per_episode,dtype=int))
            for frame in local:
                index=start+int(frame)
                sample=ds[index]
                obs={key:sample[key].unsqueeze(0) for key in config.input_features}
                batch=pre(obs)
                gt_indices=np.minimum(index+np.arange(config.n_action_steps),end-1)
                refs={'dataset_action':actions[gt_indices],
                      'actual_next':np.concatenate((states[np.minimum(gt_indices+1,end-1),6:15],actions[gt_indices,9:10]),axis=1)}
                for name,scheduler,steps in [('DDPM100',DDPMScheduler,100),('DDIM20',DDIMScheduler,20)]:
                    policy.reset()
                    policy.diffusion.noise_scheduler=scheduler.from_config(policy.diffusion.noise_scheduler.config)
                    policy.diffusion.num_inference_steps=steps
                    torch.manual_seed(42+index)
                    prediction=post(policy.predict_action_chunk(batch)).squeeze(0).cpu().numpy()
                    record={'episode':number,'frame':int(frame),'split':'val' if number in val else 'train','sampler':name,
                            'outside_workspace':int(((prediction[:,:3]<[-.6,-.6,-.01])|(prediction[:,:3]>[.6,.6,1.])).any(1).sum())}
                    for ref,truth in refs.items():
                        errors=np.linalg.norm(prediction[:,:3]-truth[:,:3],axis=1)*100
                        angles=[angle_deg(a[3:9],b[3:9]) for a,b in zip(prediction,truth)]
                        record[ref]={'first_position_error_cm':float(errors[0]),'first_angle_error_deg':angles[0],
                                     'chunk_position_error_cm':errors.tolist(),'chunk_angle_error_deg':angles,
                                     'gripper_mae':float(np.abs(prediction[:,9]-truth[:,9]).mean()),
                                     'predicted_gripper':prediction[:,9].tolist(),'target_gripper':truth[:,9].tolist()}
                    rows.append(record)
            print(f'episode {number}: evaluated {len(local)} contexts with both samplers',flush=True)
    report={'dataset':str(args.root.resolve()),'action_reference':'labels stored in the input dataset','checkpoint':str(args.policy.resolve()),'held_out_episodes':sorted(val),
            'notes':['Recorded observations, original checkpoint pre/postprocessors; no ROS connection.',
                     'actual_next is a diagnostic reference; this checkpoint was trained on legacy VR targets.',
                     'Sparse deterministic contexts per episode, not a full closed-loop success evaluation.'],
            'summary':summarize(rows),'hold_tcp_baseline':hold_baseline(rows,episodes,states,actions,config.n_action_steps),'samples':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['summary'],indent=2))
    print('REPORT',args.output,flush=True)


if __name__=='__main__':main()
